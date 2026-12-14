"""Genera parches de desgaste y reconstruye variantes completas para Center Voting."""

import argparse
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from config.dataset import CENTER_METADATA, EXCLUDED_TOWERS
from scripts.labeling.centers import ROOT, image_key
from src.cropping.structure import load_structure_mask, prepare_mask
from src.labeling.centers import adaptive_wear as wear
from src.labeling.centers import storage, synthetic

MASKS = ROOT / "data/annotations/segmentation/masks"
RAW = ROOT / "data/raw"


def reviewed():
    """Lee las fotos revisadas del manifiesto vigente."""
    return [
        ("excluded" if row["tower_id"] in EXCLUDED_TOWERS else "originals", row)
        for row, status in storage.read_label_reviews(CENTER_METADATA)
        if status == "reviewed"
    ]


def load(row):
    path = RAW / row["file_name"]
    with Image.open(path) as im:
        if im.size != (row["width"], row["height"]):
            raise ValueError(f"Dimensiones inconsistentes en {path}")
        return np.asarray(im.convert("RGB"))


def process(item, directory, seed, version=4):
    group, row = item
    path = RAW / row["file_name"]
    identity = storage.version([seed, *image_key(row)])[:16]
    photo = load(row)
    mask, state = prepare_mask(
        load_structure_mask(path, MASKS, row["tower_id"]), photo.shape[:2]
    )
    if state != "ok":
        raise ValueError(f"Máscara {state} en {path}")
    result, marks = wear.generate(
        photo, mask, row, np.random.default_rng(int(identity, 16)), version=version
    )
    for i, mark in enumerate(marks):
        x, y = mark["anchor"]
        r = wear.RADIUS
        roi = np.s_[y - r : y + r, x - r : x + r]
        pair = np.hstack((photo[roi], result[roi]))
        mark["pair"] = f"pairs/{identity}_{i}.png"
        Image.fromarray(pair).save(directory / mark["pair"], compress_level=2)
    record = {
        "group": group,
        "renderer": version,
        "seed": seed,
        "source_file_name": row["file_name"],
        "tower_id": row["tower_id"],
        "split": row["split"],
        "source_version": storage.version(row),
        "n_real": len(row["objects"]["center"]),
        "sha256": hashlib.sha256(result).hexdigest(),
        "marks": marks,
    }
    reconstruct(directory, record, photo)
    return record


def comparison_pairs(directory, records, previous):
    """Solo comparar el mismo trazo sobre la misma versión del original."""

    def key(r, m):
        return (
            r["source_version"],
            m["style"],
            m["surface"],
            tuple(m["anchor"]),
            m["seed"],
        )

    refs = {}
    for line in (previous / "variants.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row.get("renderer", 3) != 3:
            raise ValueError("El lote para comparar debe usar la versión 3.")
        for mark in row["marks"]:
            refs[key(row, mark)] = previous / mark["pair"]
    pairs = {}
    for row in records:
        for mark in row["marks"]:
            path = refs.get(key(row, mark))
            if path and path.is_file():
                pairs[mark["pair"]] = Path(os.path.relpath(path, directory)).as_posix()
    return pairs


def gallery(directory, records, previous=None):
    template = (Path(wear.__file__).with_name("wear_gallery.html")).read_text(
        encoding="utf-8"
    )
    payload = json.dumps(records).replace("<", r"\u003c")
    html = template.replace(
        "__STYLES__", json.dumps(wear.LABELS | wear.JOINT_LABELS)
    ).replace("__RECORDS__", payload)
    comparisons = comparison_pairs(directory, records, previous) if previous else {}
    html = html.replace(
        "__COMPARISONS__", json.dumps(comparisons).replace("<", r"\u003c")
    )
    storage.atomic_write(directory / "index.html", html)


def reconstruct(directory, record, original):
    """Verificar los pares incluso cuando dos ventanas contienen la misma marca."""
    photo = original.copy()
    for mark in record["marks"]:
        with Image.open(directory / mark["pair"]) as pair:
            pixels = np.asarray(pair)
        r = pixels.shape[0] // 2
        x, y = mark["anchor"]
        roi = np.s_[y - r : y + r, x - r : x + r]
        if not np.array_equal(original[roi], pixels[:, : 2 * r]):
            raise ValueError(f"Original inconsistente en {mark['pair']}")
        photo[roi] = pixels[:, 2 * r :]
        for px, py in mark["centers"]:
            if np.abs(photo[py, px].astype(int) - original[py, px]).max() < 12:
                raise ValueError(f"Centro sin contraste en {mark['pair']}")
    if hashlib.sha256(photo).hexdigest() != record["sha256"]:
        raise ValueError(
            f"Reconstrucción inconsistente para {record['source_file_name']}"
        )
    return photo


def export(directory, records, originals, destination):
    """Materializa solo las variantes activas de Train, con los centros actuales."""
    images = destination / "images"
    images.mkdir(parents=True, exist_ok=False)
    rows = []
    by_key = {
        image_key(r): r
        for group, r in originals
        if group == "originals" and r["split"] == "train"
    }
    for record in records:
        if record["group"] not in {"originals", "mathi"} or record["split"] != "train":
            continue
        source = record["source_file_name"]
        row = by_key.get((record["tower_id"], source))
        if row is None or storage.version(row) != record["source_version"]:
            raise ValueError(f"Cambió la revisión de {source}")
        photo = reconstruct(directory, record, load(row))
        centers = [mark["centers"] for mark in record["marks"]]
        filename = f"images/{record['tower_id']}_{Path(source).stem}.png"
        Image.fromarray(photo).save(destination / filename, compress_level=2)
        objects = row["objects"]
        rows.append(
            {
                **row,
                "objects": {
                    **objects,
                    "center": objects["center"]
                    + [p for stroke in centers for p in stroke],
                },
                "file_name": filename,
                "image_root": ".",
                "source_file_name": source,
                "source": "synthetic",
                "center_source": "synthetic_brush",
                "source_version": record["source_version"],
                "stroke_centers": centers,
                "synthetic_collection": "adaptive_wear",
                "renderer": record.get("renderer", 3),
            }
        )
    synthetic._publish(destination / synthetic.MANIFEST_NAME, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--version", type=int, choices=[3, 4], default=4)
    parser.add_argument("--seed", type=int, default=427)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--export-train", type=Path)
    parser.add_argument(
        "--compare-v3", type=Path, help="Carpeta con los pares y variants.jsonl de V3"
    )
    args = parser.parse_args()
    if args.compare_v3 and (args.version != 4 or args.export_train):
        parser.error("--compare-v3 solo se usa al generar V4.")
    cv2.setNumThreads(1)
    originals = reviewed()
    folder = args.output
    manifest = folder / "variants.jsonl"
    if args.export_train:
        records = [json.loads(line) for line in manifest.read_text().splitlines()]
        export(folder, records, originals, args.export_train)
        return
    (folder / "pairs").mkdir(parents=True, exist_ok=False)
    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(process, item, folder, args.seed, args.version)
            for item in originals
        ]
        for i, future in enumerate(futures, 1):
            try:
                records.append(future.result())
            except ValueError as error:
                print(error, flush=True)
            if i % 20 == 0:
                print(i, len(originals), flush=True)
    if reviewed() != originals:
        raise ValueError("Cambió la revisión durante la generación.")
    print(Counter(m["style"] for r in records for m in r["marks"]))
    if len(records) != len(originals):
        raise ValueError("Cobertura incompleta")
    synthetic._publish(manifest, records)
    gallery(folder, records, args.compare_v3)


if __name__ == "__main__":
    main()
