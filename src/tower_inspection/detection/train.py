"""Train an Ultralytics YOLO detector on a versioned export (artifacts/labeling/vNNN)."""

from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path

import yaml

from ..labeling.inventory import sha256_of
from .config import resolve_device


class TrainError(Exception):
    pass


def check_dataset(dataset_dir: Path) -> dict:
    ds = dataset_dir / "dataset.yaml"
    if not ds.exists():
        raise TrainError(f"{ds} not found: run `labeling.py export` first")
    meta = yaml.safe_load(ds.read_text(encoding="utf-8"))
    if "train" not in meta:
        raise TrainError("this export has no train images")
    if "val" not in meta:
        raise TrainError("this export has no val images: Ultralytics needs a validation set to train")
    return meta


def _git_revision(root: Path) -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10)
        return r.stdout.strip() if r.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def train(root: Path, dataset_dir: Path, cfg: dict, runs_dir: Path, name: str) -> Path:
    """Returns the path of best.pt. Writes run_manifest.json with the exact inputs."""
    check_dataset(dataset_dir)
    if (runs_dir / name).exists():
        raise TrainError(f"{runs_dir / name} already exists: use another --name (runs are never overwritten)")
    import ultralytics
    from ultralytics import YOLO

    device = resolve_device(cfg["device"])
    model = YOLO(cfg["model"])
    model.train(
        data=str((dataset_dir / "dataset.yaml").resolve()),
        epochs=int(cfg["epochs"]), imgsz=int(cfg["imgsz"]), batch=int(cfg["batch"]),
        patience=int(cfg["patience"]), device=device, seed=int(cfg["seed"]),
        workers=int(cfg["workers"]), project=str(runs_dir.resolve()), name=name,
        exist_ok=False, plots=True, verbose=True,
    )
    run = runs_dir / name
    best = run / "weights" / "best.pt"
    if not best.exists():
        raise TrainError(f"training finished but {best} does not exist")
    export_manifest = dataset_dir / "metadata" / "export_manifest.json"
    manifest = {
        "run": name,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "dataset": dataset_dir.name,
        "dataset_export_manifest_sha256": sha256_of(export_manifest) if export_manifest.exists() else None,
        "config": cfg, "device": device, "ultralytics": ultralytics.__version__,
        "git_revision": _git_revision(root), "weights": str(best.relative_to(runs_dir)),
        "weights_sha256": sha256_of(best),
    }
    (run / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return best
