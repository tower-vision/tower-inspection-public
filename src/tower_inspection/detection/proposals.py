"""Model proposals -> pre-annotations for Label Studio. No Ultralytics import here.

A proposal is a box a model suggests; it has no authority. The files written here are
kept apart from data/annotations/master/ so proposals can never be mistaken for labels:

    data/annotations/proposals/<name>/<image_id>.json      raw proposals (pixels, original image)
    artifacts/labeling/preannotations/<name>/tasks.json     Label Studio tasks with `predictions`

Rules enforced:
- towers assigned to `test` never get proposals (test labels must be independent of the model);
- towers without an assigned split get none either (the split must be frozen first);
- images that already have an annotation, or are already accepted for labeling, are not proposed again.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import quote

from ..labeling.master import load_master
from ..labeling.pilot import select_extra


class ProposalError(Exception):
    pass


def check_towers(towers: list[str], splits: dict[str, str]) -> list[str]:
    """Raise if a tower may not receive proposals; return warnings for val towers."""
    warnings = []
    for t in towers:
        split = splits.get(t)
        if split is None:
            raise ProposalError(f"{t} has no split assigned: freeze data/splits/tower_splits.csv first")
        if split == "test":
            raise ProposalError(f"{t} is a test tower: test must be labeled WITHOUT model proposals")
        if split == "val":
            warnings.append(f"{t} is a validation tower: every box must still be checked by a person, "
                            "and the model must not have been trained on it")
    return warnings


def select_to_propose(rows: list[dict], master_dir: Path, tower: str, count: int) -> list[dict]:
    """Next `count` photos of one tower with no annotation yet, spread over cameras and file names."""
    taken = {r["image_id"] for r in rows
             if r["selection_status"] == "accepted" or load_master(master_dir, r["image_id"]) is not None}
    return select_extra(rows, taken, tower, count)


def boxes_to_ls_results(boxes: list[dict], width: int, height: int) -> list[dict]:
    """boxes: [{'xyxy': [x0, y0, x1, y1] in pixels of the original image, 'conf': float}]"""
    out = []
    for b in boxes:
        x0, y0, x1, y1 = b["xyxy"]
        x0, x1 = max(0.0, min(x0, x1)), min(float(width), max(x0, x1))
        y0, y1 = max(0.0, min(y0, y1)), min(float(height), max(y0, y1))
        if x1 - x0 <= 0 or y1 - y0 <= 0:
            continue
        out.append({
            "from_name": "label", "to_name": "image", "type": "rectanglelabels",
            "original_width": width, "original_height": height, "image_rotation": 0,
            "value": {"x": x0 / width * 100, "y": y0 / height * 100,
                      "width": (x1 - x0) / width * 100, "height": (y1 - y0) / height * 100,
                      "rotation": 0, "rectanglelabels": ["coating_loss"]},
            "score": round(float(b["conf"]), 4),
        })
    return out


def local_files_url(path: Path, document_root: Path) -> str:
    rel = Path(os.path.relpath(path, document_root)).as_posix()
    return "/data/local-files/?d=" + quote(rel)


def make_task(image_id: str, url: str, width: int, height: int, boxes: list[dict],
              model_version: str) -> dict:
    results = boxes_to_ls_results(boxes, width, height)
    task = {"data": {"image": url, "image_id": image_id}, "meta": {"image_id": image_id}}
    if results:
        score = sum(r["score"] for r in results) / len(results)
        task["predictions"] = [{"model_version": model_version, "score": round(score, 4),
                                "result": results}]
    return task


def write_proposal(proposals_dir: Path, image_id: str, run: str, width: int, height: int,
                   boxes: list[dict], params: dict) -> None:
    proposals_dir.mkdir(parents=True, exist_ok=True)
    doc = {"image_id": image_id, "model_run": run, "width": width, "height": height,
           "params": params,
           "boxes": [{"xyxy": [round(v, 2) for v in b["xyxy"]], "conf": round(float(b["conf"]), 4)}
                     for b in boxes]}
    (proposals_dir / f"{image_id}.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
