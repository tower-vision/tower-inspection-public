"""Ablación V4. No prepara ni evalúa Test."""

import argparse
import json
from os.path import relpath
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.labeling.wear_trial import DARK, OLD, ROOT, cohort, storage
from scripts.pipelines.center_detection import run
from src.preprocessing.center_detection import prepare_data
from src.preprocessing.center_detection.split import load_center_regions
from src.utils.config import load_config


def inventory(name, out):
    sources = cohort()
    manifest = {"previous": OLD, "dark": DARK}.get(
        name, ROOT / name / "metadata_center.jsonl"
    )
    rows = run.synthetic_rows([manifest.resolve()], sources, out)[:300]
    reference = storage.read_label_rows(DARK)[:300]
    if len(rows) != 300:
        raise ValueError("Faltan variantes")
    for r, v in zip(rows, reference, strict=True):
        keys = ["source_file_name", "seed", "tower_id", "source_version", "file_name"]
        if name == "calibrated":
            keys.extend(["marks", "objects", "ignore_regions_xyxy"])
        if any(r.get(k) != v.get(k) for k in keys):
            raise ValueError(r["file_name"])
    val = [
        r
        for r in run.annotation_rows()
        if r["split"] == "val" and r["status"] == "reviewed"
    ]
    if len(val) != 22 or any(r["tower_id"] != "T05" for r in val):
        raise ValueError("Cambió Val")
    real = [
        dict(r, image_root=relpath(run.ANNOTATIONS / r["image_root"], out))
        for r in [*sources.values(), *val]
    ]
    run.write_manifest(out / "real.jsonl", real)
    run.write_manifest(out / "synthetic.jsonl", rows)
    for filename, split, n in [
        ("real", "train", 200),
        ("real", "val", 22),
        ("synthetic", "train", 300),
    ]:
        if len(load_center_regions(out / (filename + ".jsonl"), split)) != n:
            raise ValueError(filename)
    print(name, "Train 200 + 300, Val 22", flush=True)


def compare(paths):
    results = {p.stem: json.loads(p.read_text()) for p in paths}
    if (
        len(results) != len(paths)
        or len({r["manifest"] for r in results.values()}) != 1
        or any(r["split"] != "val" for r in results.values())
    ):
        raise ValueError("Usar nombres distintos y la misma Val")
    budget = next(iter(results.values()))["reference"]["total"]["fp_por_foto"]
    for name, r in results.items():
        t = min(
            r["curve"],
            key=lambda x: (abs(r["curve"][x]["fp_por_foto"] - budget), -int(x)),
        )
        print(
            name,
            "0.75",
            r["reference"]["total"],
            "FP similares",
            int(t) / 100,
            r["curve"][t],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/wear_trial"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--banks",
        nargs="+",
        choices=["previous", "dark", "calibrated", "thin", "connected"],
        default=["previous", "dark"],
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--compare", nargs="+", type=Path)
    args = parser.parse_args()
    if args.compare:
        return compare(args.compare)
    suite = load_config(run.CONFIG)
    exp = next(
        e for e in suite["experiments"] if e["name"] == "resnet18_sinteticas_300_p25"
    )
    config = {
        **load_config(run.CONFIG.parent / suite["base"]),
        **suite["common"],
        **exp,
    }
    if (
        config.pop("synthetic_count") != 300
        or config["synthetic_fraction"] != 0.25
        or not config["match_real_epoch_size"]
    ):
        raise ValueError("Cambió la receta")
    for name in args.banks:
        out = (args.out / name).resolve()
        out.mkdir(parents=True, exist_ok=False)
        inventory(name, out)
        (out / "config.json").write_text(json.dumps(config, indent=2))
        if args.check:
            continue
        with TemporaryDirectory(dir=out) as tmp:
            crops = prepare_data(
                out / "real.jsonl",
                Path(tmp) / "dataset",
                cropping=Path(config["cropping"]),
                synthetic_data=out / "synthetic.jsonl",
                pair_synthetic_windows=True,
            )
            run.run_experiment(config, crops, out, args.device)


if __name__ == "__main__":
    main()
