"""Genera la figura de Center Voting del informe (report/figures/11_center_voting.jpg).

Desde la raíz del proyecto:
    .venv/bin/python scripts/report/center_voting_figure.py
    .venv/bin/python scripts/report/center_voting_figure.py --weights weights/<ruta>/best.pt
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from src.models.center_detection.inference import load_detector  # noqa: E402
from src.utils.config import center_voting_checkpoint, load_config  # noqa: E402
from src.utils.report_figures import plot_center_voting_figure  # noqa: E402

PHOTO = ROOT / "data/raw/T02/detection/DJI_20261008114039_0228_D.JPG"
CROP = (1202, 964)  # esquina del recorte de 1024 px que entra al modelo
VIEW = (*CROP, 1024)  # zona que se muestra: x, y, lado (todo el recorte)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "report/figures/11_center_voting.jpg")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    params = load_config(ROOT / "config/center_detection/base.yaml")
    model = load_detector(center_voting_checkpoint(ROOT, args.weights), device=args.device)
    _, info = plot_center_voting_figure(
        model, PHOTO, CROP, VIEW,
        confidence=params["val_confidence"], merge_radius=params["val_merge_radius"],
        out=args.output,
    )
    print(f"{args.output}: {info['centers']} centros en la vista, "
          f"{info['focus_votes']} votos en el daño del detalle")


if __name__ == "__main__":
    main()
