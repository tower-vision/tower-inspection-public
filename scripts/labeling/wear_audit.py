"""Mediciones nativas. Los componentes son aproximaciones locales, no máscaras manuales."""

import argparse
import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from scripts.labeling.train_variants import (
    MASKS,
    RAW,
    load,
    load_structure_mask,
    prepare_mask,
    storage,
    wear,
)
from scripts.labeling.wear_trial import DARK, OLD, ROOT, cohort
from src.cropping import Cropper
from src.preprocessing.center_detection.prepare_data import _windows
from src.preprocessing.center_detection.split import load_center_regions
from src.utils.config import load_config

REPORT = Path(os.environ.get("WEAR_REPORT_DIR", "artifacts/wear_trial"))
Y, X = np.mgrid[-24:25, -24:25]
D = np.hypot(X, Y)
RING = (D >= 10) & (D <= 18)
CROP = Cropper()
CFG = load_config("config/crops/config.yaml")["training"]


def describe(im, x, y, tower):
    rgb = im[y - 24 : y + 25, x - 24 : x + 25]
    if rgb.shape != (49, 49, 3):
        return {}
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f")
    red = wear.paint(rgb, tower, False) & RING
    white = wear.paint(rgb, tower, True) & RING
    support = red if red.sum() >= white.sum() else white
    if support.sum() < 0.3 * RING.sum():
        return {}
    base = float(np.median(gray[support]))
    delta = base - float(np.median(gray[23:26, 23:26]))
    color = "red" if support is red else "white"
    group = f"{tower}_{color}_{'low' if base < 145 else 'high'}"
    core = gray[20:29, 20:29]
    result = {
        "group": group,
        "base": base,
        "drop": delta,
        "texture": float((core - cv2.GaussianBlur(core, (5, 5), 1)).std()),
        "edge": float(np.percentile(np.hypot(*np.gradient(core)), 90)),
    }
    binary = ((base - gray) * np.sign(delta) >= max(10, abs(delta) * 0.45)).astype(
        "uint8"
    )
    _, cc = cv2.connectedComponents(binary)
    if cc[24, 24]:
        a = cc == cc[24, 24]
        if not a[[0, -1]].any() and not a[:, [0, -1]].any():
            w, h = cv2.minAreaRect(np.argwhere(a).astype("f"))[1]
            result.update(
                length=max(w, h) + 1, aspect=(max(w, h) + 1) / (min(w, h) + 1)
            )
    return result


def inspect(item, prepared=None):
    row, parent, path = item
    real = path is None
    if prepared is None:
        photo = load(parent)
        mask, state = prepare_mask(
            load_structure_mask(RAW / parent["file_name"], MASKS, parent["tower_id"]),
            photo.shape[:2],
        )
        assert state == "ok"
    else:
        photo, mask = prepared
    centers = parent["objects"]["center"]
    if real:
        im = photo
        new = centers
    else:
        assert (
            row["source_version"] == storage.version(parent) and row["split"] == "train"
        )
        assert row["stroke_centers"] == [m["centers"] for m in row["marks"]]
        new = [pt for stroke in row["stroke_centers"] for pt in stroke]
        assert row["objects"] == {**parent["objects"], "center": centers + new}
        assert row.get("ignore_regions_xyxy", []) == parent.get(
            "ignore_regions_xyxy", []
        )
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
        with Image.open(path) as jpg:
            assert jpg.format == "JPEG"
            im = np.asarray(jpg.convert("RGB"))
        assert im.shape == photo.shape == (row["height"], row["width"], 3)
    points = np.array(row["objects"]["center"]).reshape(-1, 2)
    close = cKDTree(points).query_pairs(17)
    added_pairs = sum(j >= len(centers) for i, j in close) if not real else len(close)
    windows = _windows(
        CROP, im.shape[:2], points, mask if real else None, CFG["add_cover_windows"]
    )
    npos = sum(len(pts) > 0 for _, pts in windows)
    total = npos + min(
        len(windows) - npos,
        math.ceil(CFG["neg_per_pos"] * npos) if npos else CFG["neg_min_empty"],
    )
    density = [
        sum(w.x0 <= x < w.x0 + w.width and w.y0 <= y < w.y0 + w.height for x, y in new)
        for w, _ in windows
    ]
    active = [n for n in density if n]
    features = []
    surfaces = [m["surface"] for m in row.get("marks", []) for _ in m["centers"]]
    for i, (x, y) in enumerate(new):
        x, y = round(x), round(y)
        if not real:
            assert (
                mask[y, x]
                and wear.paint(
                    photo[y : y + 1, x : x + 1], row["tower_id"], surfaces[i] == "white"
                )[0, 0]
            )
            assert all(
                math.dist((x, y), pt) > 20
                for pt in centers + parent["objects"].get("ignore", [])
            )
            assert not any(
                a <= x < c and b <= y < d
                for a, b, c, d in parent.get("ignore_regions_xyxy", [])
            )
            diff = (
                photo[y - 2 : y + 3, x - 2 : x + 3].astype(float)
                - im[y - 2 : y + 3, x - 2 : x + 3]
            )
            assert abs(diff[2, 2]).max() >= 5
            if row.get("renderer") == 5:
                signal = abs(diff @ [0.299, 0.587, 0.114])
                assert signal[2, 2] >= 6 and (signal >= 5).sum() >= 7
            if row.get("finish") == "dark":
                assert diff[2, 2] @ [0.299, 0.587, 0.114] >= 10
        f = describe(im, x, y, row["tower_id"])
        if not real:
            f["weak"] = int((abs(diff).max(2) >= 5).sum() < 6)
        features.append(f)
    nearest = cKDTree(new).query(new, k=2)[0][:, 1].tolist() if len(new) > 1 else []
    return {
        "photo": row["file_name"],
        "scale": float(mask.mean()),
        "features": features,
        "active": active,
        "windows": total,
        "pairs": added_pairs,
        "nearest": nearest,
        "marks": len(row.get("marks", [])),
    }


def summary(data):
    features = [f for r in data for f in r["features"]]

    def stats(fs):
        result = {"n": len(fs), "dark": sum(f["drop"] > 0 for f in fs)}
        for k in ("drop", "edge", "texture", "length", "aspect"):
            a = [f[k] for f in fs if k in f]
            if a:
                result[k] = np.round(np.percentile(a, [10, 50, 90]), 2).tolist()
            if k == "length":
                result["components"] = len(a)
        return result

    def density(rs):
        active = [n for r in rs for n in r["active"]]
        near = [d for r in rs for d in r["nearest"]]
        total = sum(r["windows"] for r in rs)
        return {
            "images": len(rs),
            "centers": sum(len(r["features"]) for r in rs),
            "crops": total,
            "active": len(active),
            "per_active": np.percentile(active, [50, 90]).tolist(),
            "per_photo": np.percentile(
                [len(r["features"]) for r in rs], [10, 50, 90]
            ).tolist(),
            "distance": np.round(np.percentile(near, [10, 50, 90]), 1).tolist(),
        }

    split = np.median([r["scale"] for r in data])
    fs = [f for f in features if "group" in f]
    return dict(
        **density(data),
        marks=sum(r["marks"] for r in data),
        pairs17=sum(r["pairs"] for r in data),
        weak=sum(f.get("weak", 0) for f in features),
        scale_cut=split,
        small=density([r for r in data if r["scale"] <= split]),
        large=density([r for r in data if r["scale"] > split]),
        visual=stats(fs),
        groups={
            g: stats([f for f in fs if f["group"] == g])
            for g in sorted({f["group"] for f in fs})
        },
    )


def audit(name):
    sources = cohort()
    if name == "real":
        items = [(r, r, None) for r in sources.values()]
    else:
        p = {"previous": OLD, "dark": DARK}.get(
            name, ROOT / name / "metadata_center.jsonl"
        )
        rows = storage.read_label_rows(p)[:300]
        samples = load_center_regions(p, "train")[:300]
        expected = storage.read_label_rows(DARK)[:300]
        if name == "thin12":
            expected = expected[::25]
        assert (
            len(rows)
            == len(samples)
            == len({r["sha256"] for r in rows})
            == len(expected)
        )
        items = []
        for r, s, v in zip(rows, samples, expected, strict=True):
            assert all(
                r[k] == v[k]
                for k in ["tower_id", "source_file_name", "seed", "file_name"]
            )
            assert s.path == (p.parent / r["image_root"] / r["file_name"]).resolve()
            items.append((r, sources[r["tower_id"], r["source_file_name"]], s.path))
    with ThreadPoolExecutor(3) as pool:
        data = list(pool.map(inspect, items))
    REPORT.mkdir(exist_ok=True, parents=True)
    (REPORT / (name + ".details.json")).write_text(json.dumps(data))
    report = summary(data)
    (REPORT / (name + ".json")).write_text(json.dumps(report, indent=2))
    print(name, report["visual"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "banks",
        nargs="+",
        choices=[
            "real",
            "dark",
            "previous",
            "connected",
            "thin12",
            "thin",
            "calibrated",
        ],
    )
    if not __debug__:
        raise RuntimeError("Ejecutá sin -O para conservar las verificaciones")
    cv2.setNumThreads(1)
    for name in parser.parse_args().banks:
        audit(name)
