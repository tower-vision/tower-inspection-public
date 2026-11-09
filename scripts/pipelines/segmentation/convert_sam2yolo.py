import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing.segmentation.convert_sam2yolo import convert


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert SAM masks to YOLO labels.")
    parser.add_argument(
        "--source-dir",
        type=Path,
        required=True,
        help="Directory containing one mask folder per tower.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where YOLO labels will be saved.",
    )
    args = parser.parse_args()
    if not args.source_dir.is_dir():
        parser.error(f"Source directory does not exist: {args.source_dir}")
    try:
        convert(args.source_dir, args.output_dir)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"No se pudieron convertir las máscaras: {exc}\n")


if __name__ == "__main__":
    main()
