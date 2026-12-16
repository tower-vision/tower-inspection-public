"""Banco de Train de 1000 variantes calibrado con el inventario revisado."""

import hashlib
import json
import os
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from os.path import relpath
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from config.dataset import CENTER_SYNTHETIC_METADATA
from scripts.labeling.train_variants import (
    MASKS,
    RAW,
    load,
    load_structure_mask,
    prepare_mask,
    storage,
    training_rows,
    wear,
)
from scripts.labeling.wear_audit import describe
from scripts.labeling.wear_labels import continuous
from scripts.labeling.wear_pilot import jpeg

ROOT = Path(os.environ.get("WEAR_BANK_DIR", "data/synthetic/desgaste_v5_1000"))
CACHE = Path(os.environ.get("WEAR_BANK_CACHE", "artifacts/desgaste_v5_1000"))


def measure(row):
    path = CACHE / "train" / (storage.version(row) + ".json")
    if not path.exists():
        photo = load(row)
        features = [
            describe(photo, round(x), round(y), row["tower_id"])
            for x, y in row["objects"]["center"]
        ]
        storage.atomic_write(path, json.dumps(features))
    return json.loads(path.read_text())


def calibrate(rows):
    (CACHE / "train").mkdir(exist_ok=True, parents=True)
    groups = defaultdict(list)
    with ThreadPoolExecutor(3) as pool:
        for features in pool.map(measure, rows):
            for f in features:
                if f:
                    groups[f["group"]].append(f)
    table = {}
    for group, features in groups.items():
        if len(features) >= 20:
            table[group] = {"n": len(features)}
            for k in ("drop", "length", "aspect", "edge", "texture"):
                vals = [f[k] for f in features if k in f]
                if vals:
                    table[group][k] = (
                        np.percentile(vals, [10, 25, 50, 75, 90]).round(2).tolist()
                    )
    storage.atomic_write(CACHE / "calibration.json", json.dumps(table, indent=2))
    return table


def plan(rows):
    # Cada ronda incluye todas las fotos antes de volver a usar alguna.
    for n in range((1000 + len(rows) - 1) // len(rows)):
        groups = defaultdict(list)
        rng = random.Random(527 + n)
        for row in sorted(rows, key=lambda r: r["file_name"]):
            groups[row["tower_id"]].append(row)
        mixed = []
        for group in groups.values():
            rng.shuffle(group)
            mixed.extend(
                ((i + rng.random()) / len(group), r) for i, r in enumerate(group)
            )
        for i, (_, row) in enumerate(
            sorted(mixed, key=lambda z: z[0]), 1 + n * len(rows)
        ):
            if i > 1000:
                return
            yield i, 527 + n, row


def paint_layer(rgb, pixels, mark, tower, table):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f")
    loss = gray - cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    x, y = mark["anchor"]
    local = [(a - x + wear.RADIUS, b - y + wear.RADIUS) for a, b in mark["centers"]]
    if len(local) == 2 and continuous(loss, local):
        # Un solo centro dentro del desgaste visible y próximo al punto medio.
        cx, cy = np.mean(local, axis=0)
        yy, xx = np.indices(loss.shape)
        score = cv2.GaussianBlur(loss, (5, 5), 1) / (
            1 + ((xx - cx) ** 2 + (yy - cy) ** 2) / 64
        )
        score[loss < 18] = 0
        b, a = map(int, np.unravel_index(score.argmax(), score.shape))
        local = [(a, b)]
        mark["centers"] = [[a + x - wear.RADIUS, b + y - wear.RADIUS]]
    base = float(np.mean([gray[b, a] for a, b in local]))
    group = f"{tower}_{mark['surface']}_{'low' if base < 145 else 'high'}"
    if group not in table:
        group = f"{tower}_{mark['surface']}_high"
    rng = np.random.default_rng(mark["seed"] + 895)
    drop = np.interp(rng.uniform(10, 90), [10, 25, 50, 75, 90], table[group]["drop"])
    target = float(np.copysign(np.clip(abs(drop), rng.uniform(11, 18), 96), drop))
    peak = min(loss[b, a] for a, b in local)
    alpha = np.clip(loss / max(1, peak), 0, 1.22)
    neutral = gray[..., None] - rgb
    tint = rng.choice([[3, 0, -6], [-4, 0, 5], [6, -1, -4], [0, 0, 0]])
    delta = alpha[..., None] * (rng.uniform(0.38, 0.72) * neutral - target + tint)
    mark.update(group=group, delta=round(target, 2))
    return np.clip(np.rint(rgb + delta), 0, 255).astype("uint8")


def make_group(row, requests, table):
    photo = load(row)
    path = RAW / row["file_name"]
    mask, state = prepare_mask(
        load_structure_mask(path, MASKS, row["tower_id"]), photo.shape[:2]
    )
    if state != "ok":
        raise ValueError(path)
    surface = wear.prepare_surface(photo, mask, row)
    alt = None
    counts = [(1, 4), (5, 8), (9, 13), (14, 20), (4, 15)]
    order = counts[:4]
    random.Random(storage.version(row)).shuffle(order)
    order.append(counts[-1])
    results = []
    for i, seed in requests:
        key = storage.version([seed, row["tower_id"], row["file_name"]])[:16]
        rng = np.random.default_rng(int(key, 16))
        lo, hi = order[(seed - 527) % 5]
        # Distribución desplazada hacia el extremo superior en fotos con más fallas reales.
        n = len(row["objects"]["center"])
        q = rng.random() ** (1.65 if n < 10 else 0.6 if n > 25 else 1)
        count = lo + int(q * (hi - lo + 1))
        name = f"images/{i:04d}_{row['tower_id']}_{key}.jpg"
        dest = ROOT / name
        checkpoint = CACHE / "rows" / (dest.stem + ".json")
        if checkpoint.is_file() and dest.is_file():
            record = json.loads(checkpoint.read_text())
            if record["source_version"] != storage.version(row) or record[
                "profile_id"
            ] != storage.version(table):
                raise ValueError("Fuente distinta")
            if hashlib.sha256(dest.read_bytes()).hexdigest() == record["sha256"]:
                results.append((i, record))
                continue
        for attempt in range(14):
            if attempt and alt is None:
                red = wear.candidates(
                    photo, mask, {**row, "objects": {"center": []}}, False
                )
                alt = ([red, surface[0][1]], surface[1])
            layers = []
            image, marks = wear.generate(
                photo,
                mask,
                row,
                rng,
                surface=alt if attempt else surface,
                target_count=count,
                dark=True,
                layers=layers,
                profile=table,
            )
            if len(marks) != count and attempt < 4:
                continue
            for (roi, pixels, changed), m in zip(layers, marks, strict=True):
                im = paint_layer(photo[roi], pixels, m, row["tower_id"], table)
                image[roi][changed] = im[changed]
            strokes = [m["centers"] for m in marks]
            new = [p for c in strokes for p in c]
            pts = np.array(row["objects"]["center"] + new)
            if any(
                np.count_nonzero(((pts - p) ** 2).sum(axis=1) <= 17**2) > 1 for p in new
            ):
                continue
            content = jpeg(image)
            with Image.open(BytesIO(content)) as f:
                decoded = np.asarray(f.convert("RGB"))

            def visible(x, y, decoded=decoded):
                win = np.s_[y - 2 : y + 3, x - 2 : x + 3]
                d = abs(
                    (photo[win].astype(float) - decoded[win]) @ [0.299, 0.587, 0.114]
                )
                return d[2, 2] >= 6 and (d >= 5).sum() >= 7

            if all(visible(x, y) for x, y in new):
                break
        else:
            raise ValueError(f"Sin variante válida {name} {path}")
        dest.write_bytes(content)
        record = dict(
            row,
            file_name=name,
            image_root=relpath(ROOT.resolve(), CENTER_SYNTHETIC_METADATA.parent),
            source="synthetic",
            source_file_name=row["file_name"],
            source_version=storage.version(row),
            center_source="synthetic_brush",
            synthetic_collection="adaptive_wear",
            renderer=5,
            finish="conditional",
            profile_id=storage.version(table),
            seed=seed,
            attempt=attempt,
            stroke_centers=strokes,
            marks=marks,
            objects={**row["objects"], "center": row["objects"]["center"] + new},
            sha256=hashlib.sha256(content).hexdigest(),
        )
        storage.atomic_write(checkpoint, json.dumps(record))
        results.append((i, record))
    return results


def main():
    cv2.setNumThreads(1)
    rows = training_rows()
    if not rows or len(rows) > 1000:
        raise ValueError("Se necesita entre 1 y 1000 fuentes revisadas.")
    prior = CACHE / "sources.json"
    if prior.exists() and json.loads(prior.read_text()) != rows:
        raise ValueError(
            "Train cambió. Usá una carpeta de salida y una caché nuevas para recalibrar."
        )
    table = calibrate(rows)
    (ROOT / "images").mkdir(exist_ok=True, parents=True)
    (CACHE / "rows").mkdir(exist_ok=True, parents=True)
    storage.atomic_write(CACHE / "sources.json", json.dumps(rows))
    groups = defaultdict(list)
    for i, seed, r in plan(rows):
        groups[r["file_name"]].append((i, seed))

    def run(row):
        try:
            return make_group(row, groups[row["file_name"]], table)
        except ValueError as exc:
            print(row["file_name"], exc, flush=True)
            return []

    result = []
    with ThreadPoolExecutor(3) as pool:
        for i, res in enumerate(pool.map(run, rows), 1):
            result.extend(res)
            if i % 20 == 0:
                print(i, len(result), flush=True)
    if len(result) != 1000:
        raise ValueError(len(result))
    storage.atomic_write(
        CACHE / "staged.jsonl", "".join(json.dumps(r) + "\n" for i, r in sorted(result))
    )


if __name__ == "__main__":
    main()
