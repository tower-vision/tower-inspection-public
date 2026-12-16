"""Fotos completas. T02 sólo con --final y umbral prefijado."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch

from config.dataset import CENTER_METADATA
from scripts.pipelines.center_detection.evaluate_splits import metrics
from scripts.pipelines.center_detection.run import annotation_rows
from src.cropping import CropConfig, Cropper
from src.labeling.centers.storage import version
from src.models.center_detection.inference import detect_centers, load_detector
from src.preprocessing.center_detection.split import load_center_regions
from src.utils.config import load_config
from src.utils.points import match_points


def count(points, sample):
    result = match_points(points, sample.points, 20)
    matched = {i for i, _, _ in result["pairs"]}
    for i, (x, y) in enumerate(points):
        if i not in matched and any(
            a <= x < c and b <= y < d for a, b, c, d in sample.ignore_regions
        ):
            result["fp"] -= 1
    return [result[k] for k in ("tp", "fp", "fn")]


def report(rows):
    groups = defaultdict(list)
    for category, capture, values in rows.values():
        for key in {"total", category, capture}:
            groups[key].append(values)
    summary = {k: metrics(*map(sum, zip(*v)), len(v), []) for k, v in groups.items()}
    captures = {v[1] for v in rows.values()}
    summary["macro_capture"] = {
        k: sum(summary[g][k] for g in captures) / len(captures)
        for k in ["precision", "recall", "f1", "fp_por_foto"]
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(4)
    split = "test" if args.final else "val"
    samples = load_center_regions(CENTER_METADATA, split)
    selected = [
        r
        for r in annotation_rows()
        if r["split"] == split and (args.final or r["status"] == "reviewed")
    ]
    statuses = {Path(r["file_name"]).name: r["status"] for r in selected}
    expected = Counter(reviewed=53, pending=114) if args.final else Counter(reviewed=22)
    if Counter(statuses[s.path.name] for s in samples) != expected or {
        s.tower_id for s in samples
    } != {("T02" if args.final else "T05")}:
        raise ValueError("Inventario inesperado")
    model = load_detector(args.checkpoint, args.device)
    cropper = Cropper(CropConfig(**load_config("config/crops/config.yaml")["crop"]))
    thresholds = [75] if args.final else list(range(50, 101))
    rows = {t: {} for t in thresholds}
    for i, s in enumerate(samples):
        name = s.path.name
        category = (
            statuses[name]
            if args.final
            else ("video" if name.startswith("video_frame__") else "still")
        )
        capture = name.split("__t")[0]
        d = detect_centers(model, s.path, cropper, min(thresholds) / 100, 17)
        # Supresión greedy estable por confianza. Un voto débil nunca elimina uno fuerte.
        for t, bucket in rows.items():
            points = d.loc[d.confidence >= t / 100, ["x", "y"]].to_numpy()
            bucket[name] = (category, capture, count(points, s))
        print(i + 1, name, rows[75][name][-1], flush=True)
    if not args.final and (
        len({c for _, c, _ in rows[75].values()}) != 10
        or sum(k == "video" for k, _, _ in rows[75].values()) != 16
    ):
        raise ValueError("Cambió la composición de T05")
    reports = {t: report(r) for t, r in rows.items()}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        json.dumps(
            {
                "split": split,
                "checkpoint": str(args.checkpoint),
                "sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                "manifest": version(selected),
                "reference": reports[75],
                "counts": rows[75],
                "curve": {t: r["total"] for t, r in reports.items()},
            },
            indent=2,
        )
    )
    print(reports[75]["total"])


if __name__ == "__main__":
    main()
