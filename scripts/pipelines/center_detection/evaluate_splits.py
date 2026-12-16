"""Evalúa un checkpoint de center-voting en Train y Val sobre fotos completas.

Usa fotos completas por ventanas (como evaluate_best de run.py), los umbrales de
validación de la configuración y varios radios de matching. Infiere una sola vez
por foto y guarda metricas_splits.json y metricas_splits.csv junto al checkpoint.
"""

import argparse
import csv
import json
import sys
from os.path import relpath
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.pipelines.center_detection.run import (  # noqa: E402
    ANNOTATIONS,
    CONFIG,
    RUN_DIR,
    annotation_rows,
    ensure_originals,
    write_manifest,
)
from src.utils.config import load_config  # noqa: E402


def groups(rows, final_test=False):
    reviewed = [row for row in rows if row["status"] == "reviewed"]
    if not final_test:
        return {
            "train": [row for row in reviewed if row["split"] == "train"],
            "val": [row for row in reviewed if row["split"] == "val"],
        }
    test = [row for row in rows if row["split"] == "test"]
    return {
        "test": test,
        "test_revisadas": [row for row in test if row["status"] == "reviewed"],
        "test_pendientes": [row for row in test if row["status"] != "reviewed"],
    }


def metrics(tp, fp, fn, images, distances):
    return {
        "fotos": images,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        "fp_por_foto": fp / images if images else 0.0,
        "distancia_mediana_px": float(np.median(distances)) if distances else None,
        "distancia_p90_px": float(np.percentile(distances, 90)) if distances else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", default="resnet18_sinteticas_300_p25")
    parser.add_argument("--checkpoint", type=Path, help="Por defecto, el best.pt de la corrida.")
    parser.add_argument(
        "--final-test", action="store_true",
        help="Evalúa Test con el checkpoint final reentrenado con Train + Val.",
    )
    parser.add_argument("--run-dir", type=Path, default=RUN_DIR)
    parser.add_argument(
        "--radius",
        type=float,
        action="append",
        help="Repetí para varios radios. Por defecto, 10 px, 20 px y el radio de la suite.",
    )
    parser.add_argument("--limit", type=int, help="Solo las primeras N fotos por grupo (prueba rápida).")
    parser.add_argument("--device", default="cpu", help="cpu, cuda:0 o 0.")
    args = parser.parse_args()
    if args.final_test and args.checkpoint is None:
        parser.error("--final-test requiere --checkpoint con los pesos finales de Train + Val.")

    import torch

    from src.cropping import CropConfig, Cropper
    from src.models.center_detection.inference import detect_centers
    from src.models.factory import create_model
    from src.preprocessing.center_detection.split import load_center_regions
    from src.utils.points import match_points

    suite = load_config(CONFIG)
    experiment = {row["name"]: row for row in suite["experiments"]}[args.experiment]
    config = {**load_config(CONFIG.parent / suite["base"]), **suite["common"], **experiment}
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    best = args.checkpoint or run_dir / "models" / args.experiment / "best.pt"
    radii = sorted(set(args.radius or [10.0, config["val_match_radius"], 20.0]))
    device = f"cuda:{args.device}" if str(args.device).isdigit() else args.device

    model = create_model("center-voting", best, device=device, backbone=config["backbone"])
    cropper = Cropper(CropConfig(**load_config(ROOT / config["cropping"])["crop"]))
    confidence, merge = config["val_confidence"], config["val_merge_radius"]
    print(f"Checkpoint: {best}\nconfianza {confidence}, fusión {merge}px, radios {radii}", flush=True)

    selected = groups(annotation_rows(), final_test=args.final_test)
    if args.limit:
        selected = {name: items[: args.limit] for name, items in selected.items()}
    ensure_originals([row for items in selected.values() for row in items])

    # Infiere una vez por foto; los grupos de Test reutilizan las detecciones.
    cache = {}
    output = best.parent
    results = {}
    for name, items in selected.items():
        split = "test" if name.startswith("test") else name
        manifest = run_dir / f"eval_{name}.jsonl"
        write_manifest(
            manifest,
            [{**row, "image_root": relpath(ANNOTATIONS / row["image_root"], run_dir)} for row in items],
        )
        annotations = load_center_regions(manifest, split)
        totals = {radius: [0, 0, 0, []] for radius in radii}
        for index, sample in enumerate(annotations, 1):
            key = str(sample.path)
            if key not in cache:
                with torch.inference_mode():
                    detections = detect_centers(model, sample.path, cropper, confidence, merge)
                cache[key] = detections[["x", "y"]].to_numpy()
            centers = cache[key]
            regions = sample.ignore_regions
            for radius in radii:
                result = match_points(centers, sample.points, radius)
                fp = result["fp"]
                # Igual que evaluate: no penaliza detecciones en regiones dudosas.
                if len(regions):
                    matched = {prediction for prediction, _, _ in result["pairs"]}
                    for prediction, (x, y) in enumerate(centers):
                        if prediction not in matched and (
                            (regions[:, 0] <= x) & (x < regions[:, 2])
                            & (regions[:, 1] <= y) & (y < regions[:, 3])
                        ).any():
                            fp -= 1
                total = totals[radius]
                total[0] += result["tp"]
                total[1] += fp
                total[2] += result["fn"]
                total[3].extend(distance for _, _, distance in result["pairs"])
            print(f"\r{name}: {index}/{len(annotations)}", end="", flush=True)
        print(flush=True)
        results[name] = {
            radius: metrics(tp, fp, fn, len(annotations), distances)
            for radius, (tp, fp, fn, distances) in totals.items()
        }

    report = {
        "experimento": args.experiment,
        "checkpoint": str(best),
        "confianza": confidence,
        "radio_fusion_px": merge,
        "limite_fotos": args.limit,
        "resultados": {name: {str(r): m for r, m in by_radius.items()} for name, by_radius in results.items()},
    }
    (output / "metricas_splits.json").write_text(json.dumps(report, indent=2) + "\n")
    fields = ["grupo", "radio_px", *next(iter(next(iter(results.values())).values()))]
    with (output / "metricas_splits.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for name, by_radius in results.items():
            for radius, values in by_radius.items():
                writer.writerow({"grupo": name, "radio_px": radius, **values})

    print(f"\n{'grupo':<16}{'radio':>6}{'fotos':>6}{'P':>7}{'R':>7}{'F1':>7}{'FP/foto':>9}{'d.med':>7}")
    for name, by_radius in results.items():
        for radius, m in by_radius.items():
            med = m["distancia_mediana_px"]
            print(
                f"{name:<16}{radius:>6.0f}{m['fotos']:>6}{m['precision']:>7.3f}{m['recall']:>7.3f}"
                f"{m['f1']:>7.3f}{m['fp_por_foto']:>9.1f}{(med if med is not None else float('nan')):>7.1f}"
            )
    print(f"\nGuardado en {output / 'metricas_splits.json'} y .csv")


if __name__ == "__main__":
    main()
