"""Select the pilot set for the first labeling round.

    python pipelines/select_pilot.py            # writes data/manifests/pilot.csv
    python pipelines/select_pilot.py --per-tower 20
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tower_inspection.labeling.inventory import load_csv, write_csv  # noqa: E402
from tower_inspection.labeling.pilot import PILOT_COLUMNS, select_extra, select_pilot  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifests", type=Path, default=ROOT / "data" / "manifests")
    p.add_argument("--metadata", type=Path, default=ROOT / "data" / "external" / "metadata")
    p.add_argument("--per-tower", type=int, default=15)
    p.add_argument("--max-frames-per-video", type=int, default=2)
    p.add_argument("--extra-tower", help="select additional photos of this tower (e.g. T04); "
                   "writes pilot_extra_<TOWER>.csv and leaves pilot.csv untouched")
    p.add_argument("--extra-count", type=int, default=40)
    args = p.parse_args()

    rows = load_csv(args.manifests / "images.csv")
    if not rows:
        sys.exit("images.csv is empty: run prepare_data.py inventory first")

    if args.extra_tower:
        pilot_ids = {r["image_id"] for r in load_csv(args.manifests / "pilot.csv")}
        extra = select_extra(rows, pilot_ids, args.extra_tower, args.extra_count)
        out = args.manifests / f"pilot_extra_{args.extra_tower}.csv"
        write_csv(out, PILOT_COLUMNS, extra)
        print(f"{len(extra)} additional photos of {args.extra_tower} (none in pilot.csv)")
        for cam, n in sorted(Counter(r["camera_group"] for r in extra).items()):
            print(f"  {n:>4}  {cam}")
        print(f"Wrote {out} (pilot.csv unchanged)")
        return

    existing = load_csv(args.metadata / "paint_review_existing.csv")
    candidates = load_csv(args.metadata / "paint_review_candidates.csv")
    if not existing and not candidates:
        print(f"WARNING: no paint_review metadata under {args.metadata}; "
              "selection uses only the stratified sample")
    existing_stems = {(r["tower"], Path(r["path"]).stem) for r in existing}
    candidate_paths = {r["target_path"] for r in candidates}

    pilot = select_pilot(rows, existing_stems, candidate_paths,
                         per_tower=args.per_tower,
                         max_frames_per_video=args.max_frames_per_video)
    write_csv(args.manifests / "pilot.csv", PILOT_COLUMNS, pilot)

    print(f"Pilot: {len(pilot)} of {len(rows)} images")
    for (tower, kind), n in sorted(Counter((r["tower_id"], r["image_kind"]) for r in pilot).items()):
        print(f"  {tower:<5} {kind:<12} {n}")
    for reason, n in Counter(r["reason"] for r in pilot).most_common():
        print(f"  {n:>4}  {reason}")
    found_existing = sum(r["reason"] == "priority:paint_review_existing" for r in pilot)
    if existing and found_existing < len(existing):
        print(f"NOTE: {len(existing) - found_existing} of {len(existing)} paint_review_existing "
              "photos were not found in images.csv")
    print(f"Wrote {args.manifests / 'pilot.csv'}")


if __name__ == "__main__":
    main()