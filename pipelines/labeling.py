"""Labeling workflow: stage -> (annotate in CVAT / Label Studio) -> import -> approve -> export.

    python pipelines/labeling.py stage                       # photos named by image_id, ready to upload
    python pipelines/labeling.py mark --from-csv data/manifests/pilot.csv --status accepted --reason pilot
    python pipelines/labeling.py import --tool cvat export.xml
    python pipelines/labeling.py import --tool label-studio export.json
    python pipelines/labeling.py validate
    python pipelines/labeling.py approve --from-csv data/manifests/pilot.csv --reviewer NAME
    python pipelines/labeling.py status
    python pipelines/labeling.py export --version v001
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tower_inspection.labeling.export_yolo import ExportError, export_version  # noqa: E402
from tower_inspection.labeling.importers import parse_cvat_xml, parse_label_studio  # noqa: E402
from tower_inspection.labeling.inventory import IMAGE_COLUMNS, load_csv, write_csv  # noqa: E402
from tower_inspection.labeling.master import (  # noqa: E402
    load_classes, load_master, new_master, save_master, validate_master,
)

DATA = ROOT / "data"
RAW = DATA / "raw"
MANIFESTS = DATA / "manifests"
MASTER = DATA / "annotations" / "master"
IMPORTS = DATA / "annotations" / "imports"
SPLITS_CSV = DATA / "splits" / "tower_splits.csv"
CLASSES = ROOT / "configs" / "classes.yaml"
ARTIFACTS = ROOT / "artifacts" / "labeling"


def images() -> list[dict]:
    rows = load_csv(MANIFESTS / "images.csv")
    if not rows:
        sys.exit("images.csv is empty: run prepare_data.py inventory first")
    return rows


def ids_from_args(args, rows) -> list[str]:
    ids: list[str] = list(args.ids or [])
    if getattr(args, "from_csv", None):
        ids += [r["image_id"] for r in load_csv(Path(args.from_csv))]
    if not ids:
        sys.exit("give --ids or --from-csv")
    known = {r["image_id"] for r in rows}
    unknown = [i for i in ids if i not in known]
    if unknown:
        sys.exit(f"unknown image_id(s): {unknown[:5]}")
    return ids


def cmd_stage(args) -> None:
    rows = {r["image_id"]: r for r in images()}
    selection = load_csv(Path(args.from_csv)) if args.from_csv else None
    ids = [r["image_id"] for r in selection] if selection else sorted(rows)
    out = ARTIFACTS / "staging" / args.name
    out.mkdir(parents=True, exist_ok=True)
    for iid in ids:
        r = rows[iid]
        src = RAW / r["source_path"]
        dst = out / f"{iid}{Path(r['source_path']).suffix.lower()}"
        if dst.exists():
            continue
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    print(f"{len(ids)} photos in {out}")
    print("Upload this folder to CVAT / Label Studio: file names are the image_id.")


def cmd_mark(args) -> None:
    rows = images()
    ids = set(ids_from_args(args, rows))
    for r in rows:
        if r["image_id"] in ids:
            r["selection_status"] = args.status
            if args.reason:
                r["selection_reason"] = args.reason
    write_csv(MANIFESTS / "images.csv", IMAGE_COLUMNS, rows)
    print(f"{len(ids)} photos marked {args.status}")


def cmd_import(args) -> None:
    classes = load_classes(CLASSES)
    by_name = {v: k for k, v in classes.items()}
    info = {r["image_id"]: (int(r["width"]), int(r["height"])) for r in images()}
    path = Path(args.file)
    parse = parse_cvat_xml if args.tool == "cvat" else parse_label_studio
    parsed, problems = parse(path, by_name, info)

    imported = conflicts = imported_boxes = 0
    origins: Counter = Counter()
    for iid, objs in parsed.items():
        doc = load_master(MASTER, iid)
        if doc is not None and not args.force and (
                doc["review_status"] == "approved"
                or any(o.get("physical_defect_id") for o in doc["objects"])):
            conflicts += 1
            problems.append(f"{iid}: already approved / linked to a defect; use --force to replace")
            continue
        doc = doc or new_master(iid)
        doc["objects"] = objs
        doc["review_status"] = "needs_review"
        doc["reviewer"] = ""
        save_master(MASTER, doc)
        imported += 1
        imported_boxes += len(objs)
        origins.update(o.get("origin", "unknown") for o in objs)

    IMPORTS.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    shutil.copy2(path, IMPORTS / f"{stamp}_{args.tool}_{path.name}")
    print(f"{imported} images imported as needs_review ({imported_boxes} boxes), "
          f"{conflicts} left untouched (already approved or linked to a defect)")
    if set(origins) - {"unknown"}:
        print("  box origin:", dict(origins))
    for p in problems:
        print("  !", p)
    print("Nothing is approved yet: review the boxes, then run `approve`.")


def cmd_validate(args) -> None:
    classes = set(load_classes(CLASSES))
    known = {r["image_id"] for r in images()}
    n = bad = 0
    for p in sorted(MASTER.glob("*.json")) if MASTER.exists() else []:
        doc = json.loads(p.read_text(encoding="utf-8"))
        errs, warns = validate_master(doc, classes, expected_image_id=p.stem)
        if p.stem not in known:
            errs.append("image_id is not in images.csv")
        n += 1
        bad += bool(errs)
        for e in errs:
            print(f"ERROR   {p.stem}: {e}")
        for w in warns:
            print(f"warning {p.stem}: {w}")
    print(f"{n} master files checked, {bad} with errors")
    if bad:
        sys.exit(1)


def cmd_approve(args) -> None:
    rows = images()
    classes = set(load_classes(CLASSES))
    approved = 0
    for iid in ids_from_args(args, rows):
        doc = load_master(MASTER, iid)
        if doc is None:
            print(f"  skip {iid}: no annotation imported")
            continue
        errs, _ = validate_master(doc, classes, expected_image_id=iid)
        if errs:
            print(f"  skip {iid}: {errs[0]}")
            continue
        if not doc["objects"] and not args.allow_negatives:
            print(f"  skip {iid}: no boxes (a reviewed negative needs --allow-negatives)")
            continue
        doc["review_status"] = "approved"
        doc["reviewer"] = args.reviewer
        save_master(MASTER, doc)
        approved += 1
    print(f"{approved} approved by {args.reviewer}")


def cmd_status(args) -> None:
    rows = images()
    table: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        c = table[r["tower_id"] or "?"]
        c["images"] += 1
        c["accepted"] += r["selection_status"] == "accepted"
        doc = load_master(MASTER, r["image_id"])
        if doc is None:
            continue
        c[doc["review_status"]] += 1
        c["boxes"] += len(doc["objects"])
        c["positives"] += bool(doc["objects"])
        c["negatives"] += doc["review_status"] == "approved" and not doc["objects"]
    cols = ["images", "accepted", "needs_review", "approved", "positives", "boxes", "negatives"]
    print(f"{'tower':<6}" + "".join(f"{c:>13}" for c in cols))
    for t in sorted(table):
        print(f"{t:<6}" + "".join(f"{table[t][c]:>13}" for c in cols))


def cmd_export(args) -> None:
    try:
        qa = export_version(ROOT, args.version, RAW, MANIFESTS, MASTER, SPLITS_CSV, CLASSES, ARTIFACTS)
    except ExportError as e:
        sys.exit(f"EXPORT FAILED: {e}")
    print(f"Exported {args.version} -> {ARTIFACTS / args.version}")
    print("  images per split :", qa["images_per_split"])
    print("  objects per split:", qa["objects_per_split"])
    print("  skipped          :", qa["skipped_by_reason"])
    for w in qa["warnings"]:
        print("  warning:", w)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("stage", help="link photos named by image_id for upload to the annotation tool")
    s.add_argument("--from-csv", default=str(MANIFESTS / "pilot.csv"))
    s.add_argument("--name", default="pilot")
    s.set_defaults(fn=cmd_stage)

    m = sub.add_parser("mark", help="set selection_status in images.csv")
    m.add_argument("--ids", nargs="+")
    m.add_argument("--from-csv")
    m.add_argument("--status", required=True, choices=["pending", "accepted", "excluded"])
    m.add_argument("--reason", default="")
    m.set_defaults(fn=cmd_mark)

    i = sub.add_parser("import", help="import an annotation-tool export into master JSONs")
    i.add_argument("--tool", required=True, choices=["cvat", "label-studio"])
    i.add_argument("file")
    i.add_argument("--force", action="store_true")
    i.set_defaults(fn=cmd_import)

    v = sub.add_parser("validate", help="validate every master annotation")
    v.set_defaults(fn=cmd_validate)

    a = sub.add_parser("approve", help="mark reviewed annotations as approved")
    a.add_argument("--ids", nargs="+")
    a.add_argument("--from-csv")
    a.add_argument("--reviewer", required=True)
    a.add_argument("--allow-negatives", action="store_true",
                   help="approve images without boxes as reviewed negatives")
    a.set_defaults(fn=cmd_approve)

    st = sub.add_parser("status", help="review progress per tower")
    st.set_defaults(fn=cmd_status)

    e = sub.add_parser("export", help="export a versioned YOLO dataset")
    e.add_argument("--version", required=True, help="e.g. v001")
    e.set_defaults(fn=cmd_export)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
