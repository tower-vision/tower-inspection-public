"""Read annotation-tool exports and turn them into master-annotation objects.

Photos are staged with file names equal to their image_id (see `labeling.py stage`),
so the image_id is recovered from the file name (Label Studio and CVAT may add
a prefix; the id is searched inside the name).

Importing never approves anything: imported images become `needs_review`.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote

from .master import bbox_from_xyxy

ID_RE = re.compile(r"(?:T\d{2}|UNK)_\d{6}")


def find_image_id(text: str, known: set[str]) -> str | None:
    for m in ID_RE.findall(unquote(text)):
        if m in known:
            return m
    return None


# Label Studio marks each box with where it came from when a model proposal was loaded.
ORIGIN_FROM_LS = {"prediction": "model_proposal",
                  "prediction-changed": "model_proposal_edited",
                  "manual": "manual"}


def build_objects(image_id: str, boxes: list[tuple], width: int, height: int) -> tuple[list[dict], int]:
    """boxes: (class_id, xmin, ymin, xmax, ymax, occluded[, origin]) in pixels.
    Clips to the image, drops empty boxes, returns (objects, n_dropped).
    `origin` (optional) is stored in the object: manual / model_proposal / model_proposal_edited."""
    objects, dropped = [], 0
    kept = []
    for b in boxes:
        cid, x0, y0, x1, y1, occ = b[:6]
        origin = b[6] if len(b) > 6 else None
        x0, x1 = sorted((min(max(x0, 0.0), width), min(max(x1, 0.0), width)))
        y0, y1 = sorted((min(max(y0, 0.0), height), min(max(y1, 0.0), height)))
        if x1 - x0 <= 0 or y1 - y0 <= 0:
            dropped += 1
            continue
        kept.append((y0, x0, cid, x1, y1, occ, origin))
    kept.sort(key=lambda t: (t[0], t[1]))
    for n, (y0, x0, cid, x1, y1, occ, origin) in enumerate(kept, 1):
        objects.append({
            "observation_id": f"{image_id}_O{n:02d}",
            "class_id": cid,
            "bbox_xywhn": [round(v, 6) for v in bbox_from_xyxy(x0, y0, x1, y1, width, height)],
            "physical_defect_id": None,
            "component_id": None,
            "occluded": bool(occ),
            "truncated": False,
            **({"origin": origin} if origin else {}),
        })
    return objects, dropped


def _check_size(image_id, w, h, info, problems) -> bool:
    iw, ih = info[image_id]
    if abs(w - iw) > 1 or abs(h - ih) > 1:
        problems.append(
            f"{image_id}: tool reports {w}x{h} but the inventory has {iw}x{ih} "
            "(EXIF rotation? a resized copy?) - skipped")
        return False
    return True


def parse_cvat_xml(path: Path, classes_by_name: dict[str, int],
                   info: dict[str, tuple[int, int]]) -> tuple[dict[str, list[dict]], list[str]]:
    """CVAT for images 1.1 XML. Returns ({image_id: objects}, problems)."""
    root = ET.parse(path).getroot()
    known = set(info)
    result: dict[str, list[dict]] = {}
    problems: list[str] = []
    for img in root.iter("image"):
        name = img.get("name", "")
        iid = find_image_id(name, known)
        if iid is None:
            problems.append(f"image {name!r}: no known image_id in the name - skipped")
            continue
        w, h = int(float(img.get("width"))), int(float(img.get("height")))
        if not _check_size(iid, w, h, info, problems):
            continue
        boxes, bad = [], False
        for el in img:
            if el.tag != "box":
                problems.append(f"{iid}: unsupported shape <{el.tag}> ignored")
                continue
            label = el.get("label")
            if label not in classes_by_name:
                problems.append(f"{iid}: unknown label {label!r}")
                bad = True
                continue
            if abs(float(el.get("rotation", 0))) > 1e-6:
                problems.append(f"{iid}: rotated box not supported (axis-aligned only)")
                bad = True
                continue
            boxes.append((classes_by_name[label], float(el.get("xtl")), float(el.get("ytl")),
                          float(el.get("xbr")), float(el.get("ybr")), el.get("occluded") == "1"))
        if bad:
            problems.append(f"{iid}: skipped because of the errors above")
            continue
        objs, dropped = build_objects(iid, boxes, w, h)
        if dropped:
            problems.append(f"{iid}: {dropped} empty box(es) dropped")
        result[iid] = objs
    return result, problems


def parse_label_studio(path: Path, classes_by_name: dict[str, int],
                       info: dict[str, tuple[int, int]]) -> tuple[dict[str, list[dict]], list[str]]:
    """Label Studio JSON export (not YOLO/COCO). Uses the latest non-cancelled annotation."""
    tasks = json.loads(Path(path).read_text(encoding="utf-8"))
    known = set(info)
    result: dict[str, list[dict]] = {}
    problems: list[str] = []
    for t in tasks:
        data = t.get("data", {})
        iid = data.get("image_id") if data.get("image_id") in known else None
        iid = iid or find_image_id(str(data.get("image", "")), known)
        if iid is None:
            problems.append(f"task {t.get('id')}: no known image_id - skipped")
            continue
        anns = [a for a in t.get("annotations", []) if not a.get("was_cancelled")]
        if not anns:
            continue  # not annotated yet: stays pending
        ann = max(anns, key=lambda a: a.get("id", 0))
        boxes, bad, size = [], False, None
        for r in ann.get("result", []):
            if r.get("type") != "rectanglelabels":
                problems.append(f"{iid}: unsupported result type {r.get('type')!r} ignored")
                continue
            v = r["value"]
            w, h = int(r["original_width"]), int(r["original_height"])
            size = (w, h)
            labels = v.get("rectanglelabels", [])
            if len(labels) != 1 or labels[0] not in classes_by_name:
                problems.append(f"{iid}: invalid label {labels!r}")
                bad = True
                continue
            if abs(v.get("rotation", 0)) > 1e-6:
                problems.append(f"{iid}: rotated box not supported (axis-aligned only)")
                bad = True
                continue
            x0, y0 = v["x"] / 100 * w, v["y"] / 100 * h
            boxes.append((classes_by_name[labels[0]], x0, y0,
                          x0 + v["width"] / 100 * w, y0 + v["height"] / 100 * h, False,
                          ORIGIN_FROM_LS.get(r.get("origin"))))
        if size is not None and not _check_size(iid, size[0], size[1], info, problems):
            continue
        if bad:
            problems.append(f"{iid}: skipped because of the errors above")
            continue
        w, h = size if size else info[iid]
        objs, dropped = build_objects(iid, boxes, w, h)
        if dropped:
            problems.append(f"{iid}: {dropped} empty box(es) dropped")
        result[iid] = objs
    return result, problems
