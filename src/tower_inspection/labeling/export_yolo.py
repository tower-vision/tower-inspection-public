"""Export a versioned YOLO dataset from approved master annotations.

artifacts/labeling/v001/
    dataset.yaml
    images/{train,val,test}/<image_id>.<ext>     (hard links to data/raw when possible)
    labels/{train,val,test}/<image_id>.txt       (one line per object; empty = reviewed negative)
    metadata/  images.csv, tower_splits.csv, classes.yaml, export_manifest.json
    qa/report.json

Included: photos with selection_status == accepted, an APPROVED master annotation,
and a tower with an assigned split. Nothing is silently dropped: skipped photos
are counted by reason in qa/report.json. A version is never overwritten:
corrections produce v002.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from .inventory import IMAGE_COLUMNS, load_csv, sha256_of, write_csv
from .master import load_classes, load_master, validate_master

SPLITS = ("train", "val", "test")


class ExportError(Exception):
    pass


def load_splits(path: Path) -> dict[str, str]:
    rows = load_csv(path)
    out: dict[str, str] = {}
    for r in rows:
        split = (r.get("split") or "").strip()
        if not split:
            continue  # pending assignment: never assume a default
        if split not in SPLITS:
            raise ExportError(f"{path}: invalid split {split!r} for {r.get('tower_id')}")
        out[r["tower_id"]] = split
    return out


def _git_revision(root: Path) -> str:
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                             text=True, timeout=10)
        if rev.returncode != 0:
            return "unknown"
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "src", "pipelines", "configs"],
                               cwd=root, capture_output=True, text=True, timeout=10).stdout.strip()
        return rev.stdout.strip() + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def export_version(root: Path, version: str, raw_dir: Path, manifests_dir: Path,
                   master_dir: Path, splits_csv: Path, classes_yaml: Path,
                   out_root: Path) -> dict:
    out = out_root / version
    if out.exists():
        raise ExportError(f"{out} already exists: corrections must use a new version")

    classes = load_classes(classes_yaml)
    rows = load_csv(manifests_dir / "images.csv")
    splits = load_splits(splits_csv)
    if not splits:
        raise ExportError(f"no split assigned in {splits_csv}: assign train/val/test per tower first")

    skipped: Counter = Counter()
    skipped_ids: dict[str, list[str]] = defaultdict(list)
    chosen: list[tuple[dict, dict, str]] = []
    errors: list[str] = []
    warnings: list[str] = []

    def skip(reason: str, image_id: str) -> None:
        skipped[reason] += 1
        skipped_ids[reason].append(image_id)

    for r in rows:
        iid = r["image_id"]
        if r["selection_status"] != "accepted":
            skip(f"selection_status_{r['selection_status'] or 'empty'}", iid)
            continue
        doc = load_master(master_dir, iid)
        if doc is None:
            skip("no_annotation", iid)
            continue
        if doc["review_status"] != "approved":
            skip(f"annotation_{doc['review_status']}", iid)
            continue
        split = splits.get(r["tower_id"])
        if split is None:
            skip("tower_without_split", iid)
            continue
        errs, warns = validate_master(doc, set(classes), expected_image_id=iid)
        errors += [f"{iid}: {e}" for e in errs]
        warnings += [f"{iid}: {w}" for w in warns]
        chosen.append((r, doc, split))

    if errors:
        raise ExportError("validation errors, nothing exported:\n  " + "\n  ".join(errors[:30]))
    if not chosen:
        raise ExportError("no image is accepted + approved + assigned to a split; nothing to export")

    # A physical defect must not appear in two splits.
    defect_splits: dict[str, set[str]] = defaultdict(set)
    for _, doc, split in chosen:
        for o in doc["objects"]:
            if o.get("physical_defect_id"):
                defect_splits[o["physical_defect_id"]].add(split)
    leaks = {d: sorted(s) for d, s in defect_splits.items() if len(s) > 1}
    if leaks:
        raise ExportError(f"physical defects shared across splits: {leaks}")

    # Crops exported together with their parent annotate the same defect twice.
    exported_ids = {r["image_id"] for r, _, _ in chosen}
    for r, _, _ in chosen:
        if r.get("parent_image_id") and r["parent_image_id"] in exported_ids:
            warnings.append(f"{r['image_id']}: crop exported together with its parent "
                            f"{r['parent_image_id']} (same defect annotated twice)")

    out.mkdir(parents=True)
    try:
        files: dict[str, dict] = {}
        counts: Counter = Counter()
        objects_per_split: Counter = Counter()
        negatives: Counter = Counter()
        for r, doc, split in chosen:
            iid = r["image_id"]
            src = raw_dir / r["source_path"]
            if not src.exists():
                raise ExportError(f"missing original for {iid}: {src}")
            digest = sha256_of(src)
            if digest != r["sha256"]:
                raise ExportError(f"{iid}: file changed since inventory (sha256 mismatch); "
                                  "re-run inventory and review the annotation")
            ext = Path(r["source_path"]).suffix.lower()
            _link_or_copy(src, out / "images" / split / f"{iid}{ext}")
            lines = [f"{o['class_id']} " + " ".join(f"{v:.6f}" for v in o["bbox_xywhn"])
                     for o in doc["objects"]]
            label = out / "labels" / split / f"{iid}.txt"
            label.parent.mkdir(parents=True, exist_ok=True)
            label.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
            counts[split] += 1
            objects_per_split[split] += len(lines)
            negatives[split] += 0 if lines else 1
            files[iid] = {"split": split, "source_path": r["source_path"], "sha256": digest,
                          "label_sha256": sha256_of(label)}

        ds = {"names": {int(k): v for k, v in classes.items()}}
        for s in SPLITS:
            if counts[s]:
                ds[s] = f"images/{s}"
        (out / "dataset.yaml").write_text(yaml.safe_dump(ds, sort_keys=False), encoding="utf-8")

        meta = out / "metadata"
        meta.mkdir()
        write_csv(meta / "images.csv", IMAGE_COLUMNS + ["split"],
                  [{**r, "split": s} for r, _, s in chosen])
        shutil.copy2(splits_csv, meta / "tower_splits.csv")
        shutil.copy2(classes_yaml, meta / "classes.yaml")
        manifest = {
            "version": version,
            "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            "git_revision": _git_revision(root),
            "classes_sha256": sha256_of(classes_yaml),
            "splits_sha256": sha256_of(splits_csv),
            "files": files,
        }
        (meta / "export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        qa = {
            "version": version,
            "images_per_split": dict(counts),
            "objects_per_split": dict(objects_per_split),
            "reviewed_negatives_per_split": dict(negatives),
            "skipped_by_reason": dict(skipped),
            "skipped_image_ids": {k: v for k, v in skipped_ids.items()},
            "warnings": warnings,
        }
        (out / "qa").mkdir()
        (out / "qa" / "report.json").write_text(json.dumps(qa, indent=2), encoding="utf-8")
        return qa
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
