r"""Prepara y entrena los experimentos del YAML, combinándolos con su base.
Ejecutar desde la raíz; --config es obligatorio:
    .venv/bin/python scripts/pipelines/run_experiments.py \
      --config config/detection/experiments.yaml --device cpu
    .venv/bin/python scripts/pipelines/run_experiments.py \
      --config config/segmentation/experiments.yaml --device mps

Usar otra raíz de salida (las máscaras descargadas se detectan automáticamente):
    .venv/bin/python scripts/pipelines/run_experiments.py \
      --config config/segmentation/experiments.yaml --device 0 \
      --images data/raw --masks data/raw/annotations/segmentation/masks \
      --output data/processed/experiments_descargados

--device admite cpu, mps o 0 para CUDA. --metadata cambia el JSONL de detección.
Cada dataset va en <output>/<nombre>, nuevo o vacío; por defecto, data/processed/experiments/.
Cada experimento puede elegir otra base con base: <archivo.yaml>, relativa al YAML.
El YAML define pesos iniciales y project (YOLO) u output_dir (RF-DETR).
Imprime el mejor checkpoint.
Ver opciones con --help.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipelines.run_experiment import run_experiment
from src.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Archivo experiments.yaml de detección de cajas, centros o segmentación.",
    )
    parser.add_argument("--device", default="cpu", help="cpu, mps o 0 para CUDA.")
    parser.add_argument(
        "--model-name",
        choices=("yolo-det", "yolo-seg", "rfdetr-det", "rfdetr-seg", "center-voting"),
        help="Ejecuta solo esta familia de modelos del YAML.",
    )
    parser.add_argument("--images", type=Path, default=ROOT / "data/raw")
    parser.add_argument(
        "--metadata",
        type=Path,
        help="Reemplaza el inventario JSONL de cajas o centros.",
    )
    parser.add_argument(
        "--masks", type=Path, help="Reemplaza la raíz de máscaras configurada."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/processed/experiments",
        help="Carpeta donde se prepara un dataset por experimento.",
    )
    args = parser.parse_args()

    experiments = load_config(args.config)
    selected = experiments["experiments"]
    if args.model_name:
        selected = [e for e in selected if e["model_name"] == args.model_name]
        if not selected:
            parser.error(f"No hay experimentos de {args.model_name} en {args.config}.")
    for experiment in selected:
        experiment = experiment.copy()
        base_path = args.config.parent / experiment.pop("base", experiments["base"])
        base = load_config(base_path)
        config = {**base, **experiment}

        model_name = config.pop("model_name")
        weights = config.pop("model")
        name = config["name"]
        if model_name.startswith("rfdetr-"):
            # El nombre identifica el experimento; RF-DETR usa output_dir al entrenar.
            config.pop("name")

        print(f"Ejecutando {name} ({config['task']})", flush=True)
        best = run_experiment(
            model_name=model_name,
            weights=weights,
            images_dir=args.images,
            output_dir=args.output / name,
            config=config,
            device=args.device,
            metadata_path=args.metadata,
            masks_dir=args.masks,
        )
        print(f"Mejor checkpoint: {best}", flush=True)


if __name__ == "__main__":
    main()
