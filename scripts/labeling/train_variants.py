"""Genera el banco V4 de Train en rondas estratificadas para Center Voting."""

import argparse
import hashlib
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scripts.labeling.adaptive_batch import MASKS, RAW, image_key, load, reviewed
from src.cropping.structure import load_structure_mask, prepare_mask
from src.labeling.centers import adaptive_wear as wear
from src.labeling.centers import storage, synthetic
from src.preprocessing.center_detection.split import load_center_regions


def training_rows():
    return [r for group, r in reviewed() if group == "originals" and r["split"] == "train"]


def plan(rows):
    towers = defaultdict(list)
    for row in rows:
        towers[row["tower_id"]].append(row)
    if {t: len(v) for t, v in towers.items()} != {"T01": 58, "T04": 142}:
        raise ValueError(
            "Esta receta requiere las 58 fotos de T01 y 142 de T04 revisadas."
        )
    for seed in range(427, 431):
        rng = random.Random(seed)
        halves = [[], []]
        for tower in sorted(towers):
            group = sorted(towers[tower], key=image_key)
            rng.shuffle(group)
            for i, half in enumerate(halves):
                half.extend(group[i::2])
        for half in halves[: 1 if seed == 430 else 2]:
            rng.shuffle(half)
            for row in half:
                yield seed, row


def quantities(row, previous=False):
    """Cada original pasa por tres densidades en distinto orden."""
    rng = random.Random(storage.version(["density", *image_key(row)]))
    bands = [(1, 4), (5, 8), (9, 15)] if previous else [(1, 5), (6, 11), (12, 20)]
    counts = [rng.randint(a, b) for a, b in bands]
    rng.shuffle(counts)
    counts.append(
        rng.choice(
            [n for n in (range(4, 11) if previous else range(5, 15)) if n not in counts]
        )
    )
    return dict(zip(range(427, 431), counts, strict=True))


def generate_group(folder, row, requests, legacy=False, previous=False):
    dark = not (legacy or previous)
    path = RAW / row["file_name"]
    photo = load(row)
    mask, state = prepare_mask(
        load_structure_mask(path, MASKS, row["tower_id"]), photo.shape[:2]
    )
    if state != "ok":
        raise ValueError(f"Máscara {state} en {path}")
    surface = wear.prepare_surface(photo, mask, row)
    expanded = None
    result = []
    for index, seed in requests:
        identity = storage.version([seed, *image_key(row)])[:16]
        count = None if legacy else quantities(row, previous)[seed]
        rng = np.random.default_rng(int(identity, 16))
        name = f"images/{seed}/{index:04d}_{row['tower_id']}_{identity}.jpg"
        dest = folder / name
        for attempt in range(12):
            if attempt and expanded is None:
                # En perfiles angostos puede no alcanzar la zona cercana a los
                # centros reales. Mantener la máscara, las dudas y la continuidad.
                red = wear.candidates(
                    photo, mask, {**row, "objects": {"center": []}}, False
                )
                expanded = ([red, surface[0][1]], surface[1])
            pixels, marks = wear.generate(
                photo,
                mask,
                row,
                rng,
                surface=expanded if attempt else surface,
                target_count=count,
                dark=dark,
            )
            if count is not None and len(marks) != count:
                continue
            centers = [m["centers"] for m in marks]
            added = [p for stroke in centers for p in stroke]
            Image.fromarray(pixels).save(dest, quality=95, subsampling=0)
            with Image.open(dest) as decoded:
                decoded.load()
                if decoded.size != (row["width"], row["height"]):
                    raise ValueError(name)

                def visible(x, y):
                    difference = photo[y, x].astype(int) - decoded.getpixel((x, y))
                    if dark:
                        return difference @ [0.299, 0.587, 0.114] >= 10
                    return np.max(np.abs(difference)) >= 5

                if all(mask[y, x] and visible(x, y) for x, y in added):
                    break
        else:
            raise ValueError(f"No se pudieron ubicar {count} marcas en {path}")
        result.append(
            (
                index,
                {
                    **row,
                    "file_name": name,
                    "image_root": ".",
                    "source": "synthetic",
                    "source_file_name": row["file_name"],
                    "source_version": storage.version(row),
                    "center_source": "synthetic_brush",
                    "synthetic_collection": "adaptive_wear",
                    "renderer": 4,
                    **({"finish": "dark"} if dark else {}),
                    "seed": seed,
                    "attempt": attempt,
                    "stroke_centers": centers,
                    "marks": marks,
                    "objects": {
                        **row["objects"],
                        "center": row["objects"]["center"] + added,
                    },
                    "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                },
            )
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--previous",
        action="store_true",
        help="Reproducir la versión de 1 a 15 marcas.",
    )
    mode.add_argument(
        "--legacy",
        action="store_true",
        help="Reproducir la distribución anterior de 1 a 8 marcas.",
    )
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    originals = training_rows()
    groups = defaultdict(list)
    for index, (seed, row) in enumerate(plan(originals), 1):
        groups[image_key(row)].append((index, seed))
    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)
    for seed in range(427, 431):
        (folder / "images" / str(seed)).mkdir(parents=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(
                generate_group,
                folder,
                row,
                groups[image_key(row)],
                args.legacy,
                args.previous,
            )
            for row in originals
        ]
        for i, job in enumerate(jobs, 1):
            results.extend(job.result())
            if i % 10 == 0:
                print(f"{i}/200 originales · {len(results)} variantes", flush=True)
    records = [r for _, r in sorted(results)]
    if len({r["sha256"] for r in records}) != 700 or training_rows() != originals:
        raise ValueError("Variantes duplicadas o revisiones modificadas.")
    temp = folder / ".staged.jsonl"
    synthetic._publish(temp, records)
    if len(load_center_regions(temp, "train")) != 700:
        raise ValueError("Faltan imágenes de Train.")
    temp.replace(folder / synthetic.MANIFEST_NAME)


if __name__ == "__main__":
    main()
