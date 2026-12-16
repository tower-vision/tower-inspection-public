"""Comparación V4 con el inventario histórico, sin tocar bancos existentes."""

import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from config.dataset import CENTER_SYNTHETIC_METADATA
from scripts.labeling.train_variants import (
    generate_group,
    image_key,
    plan,
    storage,
    training_rows,
)

ROOT = Path(os.environ.get("WEAR_TRIAL_DIR", "data/synthetic/wear_trial")).resolve()
DARK = CENTER_SYNTHETIC_METADATA
OLD = ROOT / "previous/metadata_center.jsonl"


def cohort():
    rows = storage.read_label_rows(DARK)[:300]
    if len(rows) != 300:
        raise ValueError("Faltan referencias de V4 oscuro")
    live = {image_key(r): r for r in training_rows()}
    sources = {}
    for v in rows:
        key = v["tower_id"], v["source_file_name"]
        r = live[key]
        if storage.version(r) != v["source_version"]:
            raise ValueError(f"Revisión modificada en {key}")
        sources[key] = r
    if len(sources) != 200 or Counter(k[0] for k in sources) != {"T01": 58, "T04": 142}:
        raise ValueError("Cambió el inventario de Train")
    for v, (seed, r) in zip(rows, plan(sources.values())):
        if (seed, *image_key(r)) != (v["seed"], v["tower_id"], v["source_file_name"]):
            raise ValueError("Orden de fuentes o semillas incorrecto")
    return sources


def previous():
    sources = cohort()
    out = OLD.parent
    out.mkdir(exist_ok=False, parents=True)
    groups = defaultdict(list)
    for i, (seed, r) in enumerate(plan(sources.values()), 1):
        if i > 300:
            break
        (out / "images" / str(seed)).mkdir(parents=True, exist_ok=True)
        groups[image_key(r)].append((i, seed))

    def make(key):
        return generate_group(out, sources[key], groups[key], previous=True)

    with ThreadPoolExecutor(3) as pool:
        rows = [
            r for _, r in sorted(x for batch in pool.map(make, groups) for x in batch)
        ]
    archive = Path("artifacts/desgaste_v4_700_1a15/metadata_center.jsonl")
    if archive.exists():
        old = storage.read_label_rows(archive)[:300]
        print(
            "JPEG idénticos", sum(a["sha256"] == b["sha256"] for a, b in zip(rows, old))
        )
        if any(a["marks"] != b["marks"] for a, b in zip(rows, old, strict=True)):
            raise ValueError("Diferencias en las marcas del archivo histórico")
    OLD.write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    cv2.setNumThreads(1)
    previous()
