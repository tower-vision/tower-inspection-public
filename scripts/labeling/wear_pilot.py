"""Reproduce la geometría V4 antes de comprimir y modifica sólo un factor."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from scripts.labeling.train_variants import (
    MASKS,
    RAW,
    load,
    load_structure_mask,
    prepare_mask,
    storage,
    wear,
)
from scripts.labeling.wear_audit import REPORT
from scripts.labeling.wear_trial import DARK, ROOT, cohort


def jpeg(image):
    buf = BytesIO()
    Image.fromarray(image).save(buf, format="JPEG", quality=95, subsampling=0)
    return buf.getvalue()


def replay(parent, row, photo):
    mask, state = prepare_mask(
        load_structure_mask(RAW / parent["file_name"], MASKS, parent["tower_id"]),
        photo.shape[:2],
    )
    assert state == "ok"
    surface = wear.prepare_surface(photo, mask, parent)
    identity = storage.version([row["seed"], parent["tower_id"], parent["file_name"]])[
        :16
    ]
    rng = np.random.default_rng(int(identity, 16))
    for attempt in range(row["attempt"] + 1):
        if attempt == 1:
            red = wear.candidates(
                photo, mask, {**parent, "objects": {"center": []}}, False
            )
            surface = ([red, surface[0][1]], surface[1])
        layers = []
        image, marks = wear.generate(
            photo,
            mask,
            parent,
            rng,
            surface=surface,
            target_count=len(row["marks"]),
            dark=True,
            layers=layers,
        )
    if (
        marks != row["marks"]
        or hashlib.sha256(jpeg(image)).hexdigest() != row["sha256"]
    ):
        raise ValueError(f"No se pudo reconstruir {identity}")
    return layers


def calibration():
    data = json.loads((REPORT / "real.details.json").read_text())
    groups = {}
    for row in data:
        for f in row["features"]:
            if "group" in f:
                groups.setdefault(f["group"], []).append(f["drop"])
    return {
        k: np.percentile(v, [10, 25, 50, 75, 90]).tolist()
        for k, v in groups.items()
        if len(v) >= 20
    }


def finish(rgb, dark, mark, tower, table):
    # El mapa de opacidad proviene exclusivamente del desgaste original sin JPEG.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f")
    loss = gray - cv2.cvtColor(dark, cv2.COLOR_RGB2GRAY)
    x, y = mark["anchor"]
    core = [(b - y + wear.RADIUS, a - x + wear.RADIUS) for a, b in mark["centers"]]
    base = float(np.mean([gray[i, j] for i, j in core]))
    levels = table.get(
        f"{tower}_{mark['surface']}_{'low' if base < 145 else 'high'}",
        table[f"{tower}_{mark['surface']}_high"],
    )
    q = np.random.default_rng(mark["seed"]).uniform(10, 90)
    target = float(np.interp(q, [10, 25, 50, 75, 90], levels))
    target = float(np.copysign(np.clip(abs(target), 13, 95), target))
    peak = min(loss[i, j] for i, j in core)
    alpha = np.clip(loss / max(1, peak), 0, 1.25)
    # Metal menos saturado. Conservar los gradientes y el ruido del soporte.
    neutral = gray[..., None] - rgb
    change = alpha[..., None] * (0.56 * neutral - target)
    return np.clip(np.rint(rgb + change), 0, 255).astype("uint8"), target


def render(row, parent, mode, out, table):
    photo = load(parent)
    layers = replay(parent, row, photo)
    image = photo.copy()
    indices = list(range(len(layers)))
    if mode == "thin":
        indices = sorted(
            np.random.default_rng(row["marks"][0]["seed"])
            .choice(len(layers), (len(layers) + 1) // 2, replace=False)
            .tolist()
        )
    marks = []
    targets = []
    for idx in indices:
        roi, pixels, changed = layers[idx]
        mark = row["marks"][idx]
        if mode == "calibrated":
            pixels, target = finish(photo[roi], pixels, mark, row["tower_id"], table)
            targets.append(target)
        image[roi][changed] = pixels[changed]
        marks.append(mark)
    strokes = [m["centers"] for m in marks]
    added = [p for c in strokes for p in c]
    content = jpeg(image)
    with Image.open(BytesIO(content)) as jpg:
        decoded = np.asarray(jpg.convert("RGB"))
    for x, y in added:
        roi = np.s_[y - 2 : y + 3, x - 2 : x + 3]
        diff = abs((decoded[roi].astype(float) - photo[roi]) @ [0.299, 0.587, 0.114])
        if diff[2, 2] < 5 or (diff >= 5).sum() < 6:
            raise ValueError((row["file_name"], x, y, diff))
    dest = out / row["file_name"]
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_bytes(content)
    return dict(
        row,
        image_root=".",
        finish="conditional" if mode == "calibrated" else "dark",
        generation={
            "mode": mode,
            "reference_sha256": row["sha256"],
            "indices": indices,
            "targets": targets,
            "quality": 95,
            "subsampling": 0,
            "calibration": table,
        },
        marks=marks,
        stroke_centers=strokes,
        objects={**parent["objects"], "center": parent["objects"]["center"] + added},
        sha256=hashlib.sha256(content).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["calibrated", "thin"])
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Piloto de densidad sobre 12 variantes equiespaciadas",
    )
    args = parser.parse_args()
    mode = args.mode
    if args.sample and mode != "thin":
        parser.error("--sample requiere thin")
    variants = storage.read_label_rows(DARK)[:300]
    if args.sample:
        variants = variants[::25]
    cv2.setNumThreads(1)
    sources = cohort()
    out = ROOT / ("thin12" if args.sample else mode)
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise FileExistsError(out)
    table = calibration() if mode == "calibrated" else {}

    def make(r):
        return render(
            r, sources[r["tower_id"], r["source_file_name"]], mode, out, table
        )

    with ThreadPoolExecutor(3) as pool:
        records = list(pool.map(make, variants))
    assert len(records) == (12 if args.sample else 300) and cohort() == sources
    storage.atomic_write(
        out / "metadata_center.jsonl", "".join(json.dumps(r) + "\n" for r in records)
    )


if __name__ == "__main__":
    main()
