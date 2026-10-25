"""Master annotation: one JSON per image (data/annotations/master/<image_id>.json).

Schema (see the project blueprint):
{
  "image_id": "T02_000184",
  "review_status": "pending" | "needs_review" | "approved",
  "reviewer": "", "notes": "",
  "objects": [{
      "observation_id": "T02_000184_O01",
      "class_id": 0,
      "bbox_xywhn": [xc, yc, w, h],        # normalized to the ORIGINAL image, origin top-left
      "physical_defect_id": null | "T02_D017",
      "component_id": null | str,
      "occluded": false, "truncated": false }]
}
An approved master with objects == [] is a reviewed negative. A missing or
pending master is NOT a negative.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

import yaml

REVIEW_STATUSES = ("pending", "needs_review", "approved")
EPS = 2e-6  # tolerance for boxes touching the image border after rounding


def load_classes(path: Path) -> dict[int, str]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return {int(k): str(v) for k, v in data["classes"].items()}


def new_master(image_id: str) -> dict:
    return {"image_id": image_id, "review_status": "pending", "reviewer": "",
            "notes": "", "objects": []}


def master_path(master_dir: Path, image_id: str) -> Path:
    return Path(master_dir) / f"{image_id}.json"


def load_master(master_dir: Path, image_id: str) -> dict | None:
    p = master_path(master_dir, image_id)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def save_master(master_dir: Path, doc: dict) -> None:
    p = master_path(master_dir, doc["image_id"])
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, p)


def bbox_from_xyxy(xmin: float, ymin: float, xmax: float, ymax: float,
                   width: float, height: float) -> list[float]:
    """Pixel corners -> [xc, yc, w, h] normalized by the original image size."""
    return [(xmin + xmax) / (2 * width), (ymin + ymax) / (2 * height),
            (xmax - xmin) / width, (ymax - ymin) / height]


def _iou(a: list[float], b: list[float]) -> float:
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = min(ax1, bx1) - max(ax0, bx0), min(ay1, by1) - max(ay0, by0)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate_master(doc: dict, class_ids: set[int],
                    expected_image_id: str | None = None) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Numerical validity does not confirm visual correctness."""
    errors: list[str] = []
    warnings: list[str] = []
    iid = doc.get("image_id")
    if not iid:
        errors.append("missing image_id")
    elif expected_image_id and iid != expected_image_id:
        errors.append(f"image_id {iid!r} does not match file name {expected_image_id!r}")
    if doc.get("review_status") not in REVIEW_STATUSES:
        errors.append(f"invalid review_status {doc.get('review_status')!r}")
    objs = doc.get("objects")
    if not isinstance(objs, list):
        errors.append("objects must be a list")
        return errors, warnings

    seen: set[str] = set()
    valid_boxes: list[tuple[int, list[float], int]] = []
    for i, o in enumerate(objs):
        tag = f"objects[{i}]"
        oid = o.get("observation_id")
        if not oid or not isinstance(oid, str):
            errors.append(f"{tag}: missing observation_id")
        elif oid in seen:
            errors.append(f"{tag}: duplicate observation_id {oid}")
        else:
            seen.add(oid)
        cid = o.get("class_id")
        if isinstance(cid, bool) or cid not in class_ids:
            errors.append(f"{tag}: unknown class_id {cid!r}")
        bb = o.get("bbox_xywhn")
        if not (isinstance(bb, list) and len(bb) == 4 and all(_is_number(v) for v in bb)):
            errors.append(f"{tag}: bbox_xywhn must be 4 finite numbers")
            continue
        xc, yc, w, h = bb
        if w <= 0 or h <= 0:
            errors.append(f"{tag}: width and height must be positive")
            continue
        if xc - w / 2 < -EPS or xc + w / 2 > 1 + EPS or yc - h / 2 < -EPS or yc + h / 2 > 1 + EPS:
            errors.append(f"{tag}: box extends outside the image")
            continue
        for key in ("occluded", "truncated"):
            if key in o and not isinstance(o[key], bool):
                errors.append(f"{tag}: {key} must be true/false")
        for key in ("physical_defect_id", "component_id"):
            v = o.get(key)
            if v is not None and not (isinstance(v, str) and v):
                errors.append(f"{tag}: {key} must be null or a non-empty string")
        valid_boxes.append((i, bb, cid))

    for a in range(len(valid_boxes)):
        for b in range(a + 1, len(valid_boxes)):
            (i, bi, _), (j, bj, _) = valid_boxes[a], valid_boxes[b]
            v = _iou(bi, bj)
            if v > 0.5:
                warnings.append(f"objects[{i}] and objects[{j}] overlap strongly (IoU {v:.2f})")
    return errors, warnings
