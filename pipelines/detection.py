"""Detection flow: train -> evaluate -> propose boxes for human review.

    python pipelines/detection.py train --dataset v001 --name boot_v001
    python pipelines/detection.py eval  --run boot_v001 --dataset v001 --split val
    python pipelines/detection.py propose --run boot_v001 --tower T04 --count 60 --batch b01

`propose` never writes annotations: it writes pre-annotations for Label Studio and
stages the photos. Boxes only become labels after a person corrects and approves them
(`labeling.py import` -> `validate` -> `approve`).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tower_inspection.detection.config import load_config  # noqa: E402
from tower_inspection.detection.proposals import (  # noqa: E402
    ProposalError, check_towers, local_files_url, make_task, select_to_propose, write_proposal,
)
from tower_inspection.labeling.export_yolo import load_splits  # noqa: E402
from tower_inspection.labeling.inventory import IMAGE_COLUMNS, load_csv, write_csv  # noqa: E402
from tower_inspection.labeling.pilot import PILOT_COLUMNS  # noqa: E402

DATA = ROOT / "data"
RAW = DATA / "raw"
MANIFESTS = DATA / "manifests"
MASTER = DATA / "annotations" / "master"
PROPOSALS = DATA / "annotations" / "proposals"
SPLITS_CSV = DATA / "splits" / "tower_splits.csv"
LABELING = ROOT / "artifacts" / "labeling"
RUNS = ROOT / "artifacts" / "detection" / "runs"
CONFIG = ROOT / "configs" / "detection.yaml"


def _cfg(args) -> dict:
    return load_config(CONFIG, {"model": getattr(args, "model", None), "epochs": getattr(args, "epochs", None),
                                "imgsz": getattr(args, "imgsz", None), "batch": getattr(args, "batch_size", None),
                                "device": getattr(args, "device", None)})


def cmd_train(args) -> None:
    from tower_inspection.detection.train import TrainError, train
    cfg = _cfg(args)
    try:
        best = train(ROOT, LABELING / args.dataset, cfg, RUNS, args.name)
    except TrainError as e:
        sys.exit(f"TRAIN FAILED: {e}")
    print(f"\nBest weights: {best}")
    print(f"Next: python pipelines/detection.py eval --run {args.name} --dataset {args.dataset} --split val")


def cmd_eval(args) -> None:
    from tower_inspection.detection.evaluate import evaluate
    if args.split == "test" and not args.final:
        sys.exit("The test split is for the final measurement only. Add --final if you are sure "
                 "(do not tune anything on test).")
    weights = RUNS / args.run / "weights" / "best.pt"
    if not weights.exists():
        sys.exit(f"{weights} not found")
    res = evaluate(weights, LABELING / args.dataset, args.split, _cfg(args), RUNS / args.run)
    for k, v in res.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")


def cmd_propose(args) -> None:
    from tower_inspection.detection.predict import predict_images
    cfg = _cfg(args)
    conf = args.conf if args.conf is not None else float(cfg["propose_conf"])
    iou = float(cfg["propose_iou"])
    name = f"{args.run}_{args.batch}"
    weights = RUNS / args.run / "weights" / "best.pt"
    if not weights.exists():
        sys.exit(f"{weights} not found: train first")
    if (PROPOSALS / name).exists():
        sys.exit(f"{PROPOSALS / name} already exists: use another --batch")

    rows = load_csv(MANIFESTS / "images.csv")
    by_id = {r["image_id"]: r for r in rows}
    try:
        for w in check_towers(args.tower, load_splits(SPLITS_CSV)):
            print("WARNING:", w)
    except ProposalError as e:
        sys.exit(f"REFUSED: {e}")

    chosen: list[dict] = []
    for t in args.tower:
        part = select_to_propose(rows, MASTER, t, args.count)
        print(f"{t}: {len(part)} photos without annotation selected")
        chosen += part
    if not chosen:
        sys.exit("nothing to propose: no unannotated photos left in those towers")

    paths = [RAW / by_id[r["image_id"]]["source_path"] for r in chosen]
    print(f"Running {weights.name} on {len(paths)} photos (conf>={conf}) ...")
    preds = predict_images(weights, paths, int(cfg["imgsz"]), conf, iou, cfg["device"])

    stage = LABELING / "staging" / name
    stage.mkdir(parents=True, exist_ok=True)
    tasks, n_boxes, with_boxes, skipped = [], 0, 0, []
    for r, pr in zip(chosen, preds):
        iid = r["image_id"]
        inv = by_id[iid]
        w, h = int(inv["width"]), int(inv["height"])
        src = RAW / inv["source_path"]
        dst = stage / f"{iid}{Path(inv['source_path']).suffix.lower()}"
        if not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        boxes = pr["boxes"]
        if (pr["width"], pr["height"]) != (w, h):
            skipped.append(f"{iid}: model saw {pr['width']}x{pr['height']}, inventory has {w}x{h} "
                           "(EXIF rotation?) - proposals dropped")
            boxes = []
        write_proposal(PROPOSALS / name, iid, args.run, w, h, boxes,
                       {"conf": conf, "iou": iou, "imgsz": int(cfg["imgsz"])})
        tasks.append(make_task(iid, local_files_url(dst, ROOT), w, h, boxes, name))
        n_boxes += len(boxes)
        with_boxes += bool(boxes)

    pre = LABELING / "preannotations" / name
    pre.mkdir(parents=True, exist_ok=True)
    (pre / "tasks.json").write_text(json.dumps(tasks, indent=2), encoding="utf-8")

    batch_rows = [{**{c: r[c] for c in PILOT_COLUMNS if c != "reason"}, "reason": f"proposal:{name}"}
                  for r in chosen]
    write_csv(MANIFESTS / f"proposals_{name}.csv", PILOT_COLUMNS, batch_rows)
    ids = {r["image_id"] for r in chosen}
    for r in rows:
        if r["image_id"] in ids:
            r["selection_status"] = "accepted"
            r["selection_reason"] = f"proposal:{name}"
    write_csv(MANIFESTS / "images.csv", IMAGE_COLUMNS, rows)

    print(f"\n{len(chosen)} photos, {n_boxes} proposed boxes ({with_boxes} photos with at least one box)")
    for t, n in sorted(Counter(r["tower_id"] for r in chosen).items()):
        print(f"  {t}: {n}")
    for s in skipped:
        print("  !", s)
    print(f"""
Tasks:     {pre / 'tasks.json'}
Photos:    {stage}
Batch CSV: {MANIFESTS / f'proposals_{name}.csv'}

In Label Studio:
  1. Settings -> Cloud Storage -> Add Source Storage -> Local files
     path: {pre}
     leave "Treat every bucket object as a source file" OFF (this is a JSON of tasks)
     -> Add Storage -> Sync Storage
  2. Settings -> Annotation: turn on "Use predictions to prelabel" (model version: {name}).
     Without it, open the task and copy the prediction into the annotation.
  3. For each photo: delete wrong boxes, fix the edges, draw the missing ones, Submit.
     Photos with no defect: Submit with no boxes only if you really checked them.
  4. Export -> JSON, then:
       python pipelines/labeling.py import --tool label-studio EXPORT.json
       python pipelines/labeling.py validate
       python pipelines/labeling.py approve --from-csv data/manifests/proposals_{name}.csv --reviewer NAME
""")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(s):
        s.add_argument("--model")
        s.add_argument("--imgsz", type=int)
        s.add_argument("--device", help="auto | mps | cpu | 0")

    t = sub.add_parser("train", help="train on a versioned export")
    t.add_argument("--dataset", required=True, help="export version, e.g. v001")
    t.add_argument("--name", required=True, help="run name, e.g. boot_v001")
    t.add_argument("--epochs", type=int)
    t.add_argument("--batch-size", dest="batch_size", type=int)
    common(t)
    t.set_defaults(fn=cmd_train)

    e = sub.add_parser("eval", help="evaluate a run on val (or test with --final)")
    e.add_argument("--run", required=True)
    e.add_argument("--dataset", required=True)
    e.add_argument("--split", choices=["val", "test"], default="val")
    e.add_argument("--final", action="store_true")
    common(e)
    e.set_defaults(fn=cmd_eval)

    pr = sub.add_parser("propose", help="propose boxes on unannotated photos, for human correction")
    pr.add_argument("--run", required=True)
    pr.add_argument("--tower", nargs="+", required=True)
    pr.add_argument("--count", type=int, default=40, help="photos per tower")
    pr.add_argument("--batch", default="b01")
    pr.add_argument("--conf", type=float)
    common(pr)
    pr.set_defaults(fn=cmd_propose)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
