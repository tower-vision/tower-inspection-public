import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from ultralytics.data.converter import convert_segment_masks_to_yolo_seg


def convert(source_dir: Path, output_dir: Path) -> None:
    for tower_masks in sorted(source_dir.iterdir()):
        if not tower_masks.is_dir():
            continue
        with TemporaryDirectory() as temp_dir:
            for mask_path in sorted(tower_masks.iterdir()):
                if not mask_path.is_file() or mask_path.suffix.lower() not in {
                    ".png",
                    ".jpg",
                    ".jpeg",
                }:
                    continue
                with Image.open(mask_path) as image:
                    mask = image.convert("L").point(lambda pixel: int(pixel > 0))
                    mask.save(Path(temp_dir) / f"{mask_path.stem}.png")

            convert_segment_masks_to_yolo_seg(
                masks_dir=temp_dir,
                output_dir=str(output_dir / tower_masks.name),
                classes=1,
            )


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
    convert(args.source_dir, args.output_dir)


if __name__ == "__main__":
    main()
