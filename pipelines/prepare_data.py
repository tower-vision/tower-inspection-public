"""Data preparation: download from Hugging Face and build manifests.

Usage (from the project root, virtualenv active, `pip install -e .` done):
    export HF_TOKEN=...            # never commit it
    python pipelines/prepare_data.py list
    python pipelines/prepare_data.py download --include "*/zoom/*"
    python pipelines/prepare_data.py inventory
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tower_inspection.data_access.hf_download import download_dataset
from tower_inspection.labeling.inventory import (
    build_images_inventory,
    ensure_towers_csv,
    summarize,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = "tower-vision/tower-data"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="Download (part of) the HF dataset")
    d.add_argument("--repo", default=DEFAULT_REPO)
    d.add_argument("--dest", type=Path, default=ROOT / "data" / "raw")
    d.add_argument("--include", nargs="+", required=True, metavar="PATTERN",
                   help='glob patterns to download, e.g. "*/zoom/*" "T05/panoramic/*"')

    ls = sub.add_parser("list", help="Show size per folder without downloading")
    ls.add_argument("--repo", default=DEFAULT_REPO)

    i = sub.add_parser("inventory", help="Build data/manifests/images.csv and towers.csv")
    i.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    i.add_argument("--manifests", type=Path, default=ROOT / "data" / "manifests")

    args = p.parse_args()

    if args.cmd == "list":
        from huggingface_hub import HfApi

        totals: dict[str, int] = {}
        for f in HfApi().list_repo_tree(args.repo, repo_type="dataset", recursive=True):
            if hasattr(f, "size"):
                key = "/".join(f.path.split("/")[:2])
                totals[key] = totals.get(key, 0) + f.size
        for key, size in sorted(totals.items()):
            print(f"{size / 1e9:8.2f} GB  {key}")
    elif args.cmd == "download":
        path = download_dataset(args.repo, args.dest, allow_patterns=args.include)
        print(f"Downloaded to {path}")
    else:
        try:
            from tqdm import tqdm
        except ImportError:
            tqdm = None
        rows = build_images_inventory(args.raw, args.manifests, progress=tqdm)
        ensure_towers_csv(args.manifests)
        print(summarize(rows))
        print(f"Wrote {args.manifests / 'images.csv'}")


if __name__ == "__main__":
    main()
