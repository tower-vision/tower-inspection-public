"""Compare SAM outline postprocessing at native resolution, without using test.

Run from the repository root:
    .venv/bin/python scripts/analysis/evaluate_sam_outlines.py

Writes candidate PNG masks, per-image metrics and visual review panels to a new
artifact directory. SAM pixel retention is a proxy, not ground-truth accuracy.
No training, production configuration changes or SAM inference are performed.
"""

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from config.dataset import SPLIT_TOWERS
from src.cropping.cropper import Cropper
from src.cropping.geometry import transform_box
from src.cropping.labels import load_annotations
from src.cropping.structure import filter_small_components
from src.utils.config import load_config

METHODS = ("external", "hull", "close_1pct", "close_3pct")
TITLES = {
    "sam": "SAM original",
    "external": "YOLO actual: exterior relleno",
    "hull": "Envolvente convexa",
    "close_1pct": "Cierre 1% + simplificacion",
    "close_3pct": "Cierre 3% + simplificacion",
}


def contours_of(mask):
    return cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]


def filled_polygons(contours, shape):
    result = np.zeros(shape, np.uint8)
    valid = [c for c in contours if len(c) >= 3]
    # Separate fills avoid the even/odd hole rule for nested external contours.
    for contour in valid:
        cv2.fillPoly(result, [contour], 1)
    return result, sum(len(c) for c in valid), len(valid)


def candidates(mask):
    external = contours_of(mask)
    yield "external", *filled_polygons(external, mask.shape), 0, 0.0

    # Same geometric area threshold as the hull proposed in the conversation.
    valid = [c for c in external if cv2.contourArea(c) >= 100]
    hull = [cv2.convexHull(np.concatenate(valid))] if valid else []
    yield "hull", *filled_polygons(hull, mask.shape), 0, 0.0

    clean = filter_small_components(mask, 100)
    epsilon = max(1.0, 0.002 * math.hypot(*mask.shape))
    for name, fraction in (("close_1pct", 0.01), ("close_3pct", 0.03)):
        kernel_size = max(3, round(min(mask.shape) * fraction) | 1)
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
        )
        closed = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)
        contours = []
        for contour in contours_of(closed):
            if len(contour) < 3:
                continue
            polygon = cv2.approxPolyDP(contour, epsilon, True)
            contours.append(polygon if len(polygon) >= 3 else contour)
        yield name, *filled_polygons(contours, mask.shape), kernel_size, epsilon


def window_keys(plan):
    return {(w.x0, w.y0, w.width, w.height) for w in plan.windows}


def box_coverage(record, windows, training):
    if record is None or record.get("status") != "reviewed":
        return 0, 0
    boxes = record["objects"]["bbox"]
    covered = 0
    for x, y, width, height in boxes:
        box = (x, y, x + width, y + height)
        for window in windows:
            hit = transform_box(
                box, window, training["min_area_keep"], training["min_side"]
            )
            if hit is not None and hit[4] != "reject":
                covered += 1
                break
    return len(boxes), covered


def photo_index(images_root, towers):
    result = {}
    for tower in towers:
        photos = sorted(
            (
                p
                for p in (images_root / tower).rglob("*")
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            ),
            key=lambda p: (
                {"detection": 0, "panoramic": 1}.get(p.parent.name, 2),
                str(p),
            ),
        )
        for photo in photos:
            result.setdefault((tower, photo.name), photo)
            result.setdefault((tower, photo.stem), photo)
    return result


def summarize(rows):
    summaries = {}
    for group in ("all", "train", "val", *sorted({r["tower"] for r in rows})):
        summaries[group] = {}
        for method in ("sam", *METHODS):
            selected = [
                r
                for r in rows
                if r["method"] == method
                and (group == "all" or r["split"] == group or r["tower"] == group)
            ]
            if not selected:
                continue

            def values(key, records=selected):
                return np.array([r[key] for r in records], dtype=float)

            summaries[group][method] = {
                "images": len(selected),
                "area_ratio_median": float(np.median(values("area_ratio"))),
                "area_ratio_p95": float(np.quantile(values("area_ratio"), 0.95)),
                "area_ratio_max": float(max(values("area_ratio"))),
                "pooled_area_ratio": sum(r["area"] for r in selected)
                / max(1, sum(r["sam_area"] for r in selected)),
                "sam_retention_pooled": sum(r["intersection"] for r in selected)
                / max(1, sum(r["sam_area"] for r in selected)),
                "sam_retention_p05": float(np.quantile(values("sam_retention"), 0.05)),
                "sam_retention_min": float(min(values("sam_retention"))),
                "images_below_99pct_retention": int(
                    sum(values("sam_retention") < 0.99)
                ),
                "added_area_image_fraction_median": float(
                    np.median(values("added_fraction"))
                ),
                "added_area_image_fraction_p95": float(
                    np.quantile(values("added_fraction"), 0.95)
                ),
                "vertices_median": float(np.median(values("vertices"))),
                "polygons_median": float(np.median(values("polygons"))),
                "windows_total": sum(r["windows"] for r in selected),
                "grid_windows_total": sum(r["grid_windows"] for r in selected),
                "windows_added_vs_sam": sum(r["windows_added"] for r in selected),
                "windows_lost_vs_sam": sum(r["windows_lost"] for r in selected),
                "images_windows_changed": sum(r["windows_changed"] for r in selected),
                "reviewed_boxes": sum(r["reviewed_boxes"] for r in selected),
                "boxes_with_usable_window": sum(r["boxes_covered"] for r in selected),
                "processing_seconds": sum(r["seconds"] for r in selected),
            }
    return summaries


def font(size=18):
    for path in (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def export_existing_labels(args):
    """Recover polygon edges with 1 px tolerance instead of exporting stair steps."""
    source = args.output / args.export_existing_labels / "masks"
    destination = source.parent / "labels"
    if not source.is_dir():
        raise FileNotFoundError(source)
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError(f"La salida debe ser nueva o vacia: {destination}")
    rows = []
    for path in sorted(source.rglob("*.png")):
        mask = (cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)
        height, width = mask.shape
        contours = [c for c in contours_of(mask) if len(c) >= 3]
        polygons = []
        for contour in contours:
            polygon = cv2.approxPolyDP(contour, 1.0, True)
            polygons.append(polygon if len(polygon) >= 3 else contour)
        restored = np.zeros_like(mask)
        lines = []
        for polygon in polygons:
            points = polygon.reshape(-1, 2) / np.array([width, height])
            line = "0 " + " ".join(f"{value:.6f}" for value in points.flat)
            lines.append(line)
            # Validate the actual serialized coordinates, including rounding.
            decoded = np.array(line.split()[1:], dtype=float).reshape(-1, 2)
            assert (
                np.isfinite(decoded).all() and ((decoded >= 0) & (decoded <= 1)).all()
            )
            pixels = np.rint(decoded * [width, height]).astype(np.int32)
            cv2.fillPoly(restored, [pixels], 1)
        relative = path.relative_to(source)
        target = destination / relative.with_suffix(".txt")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines) + "\n")
        intersection = int(np.count_nonzero(restored & mask))
        union = int(np.count_nonzero(restored | mask))
        original = (cv2.imread(str(args.masks / relative), 0) > 0).astype(np.uint8)
        rows.append(
            {
                "mask": str(relative),
                "existing_converter_vertices": sum(map(len, contours)),
                "exported_vertices": sum(map(len, polygons)),
                "polygons": len(polygons),
                "iou_to_candidate_mask": intersection / union,
                "candidate_mask_retention": intersection / int(mask.sum()),
                "sam_retention": int(np.count_nonzero(restored & original))
                / int(original.sum()),
            }
        )
    with (source.parent / "vector_export.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "method": args.export_existing_labels,
        "images": len(rows),
        "epsilon_px": 1.0,
        "median_existing_converter_vertices": float(
            np.median([r["existing_converter_vertices"] for r in rows])
        ),
        "median_exported_vertices": float(
            np.median([r["exported_vertices"] for r in rows])
        ),
        "minimum_iou_to_candidate_mask": min(r["iou_to_candidate_mask"] for r in rows),
        "median_iou_to_candidate_mask": float(
            np.median([r["iou_to_candidate_mask"] for r in rows])
        ),
        "minimum_sam_retention": min(r["sam_retention"] for r in rows),
    }
    (source.parent / "vector_export_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2), flush=True)


def review_panels(rows, args, photos):
    by_image = defaultdict(dict)
    for row in rows:
        by_image[row["mask"]][row["method"]] = row
    selected = []
    # Evenly spaced samples in each tower, independent of model metrics.
    for tower in args.towers:
        names = sorted(k for k, v in by_image.items() if v["sam"]["tower"] == tower)
        for index in np.linspace(0, len(names) - 1, min(5, len(names)), dtype=int):
            selected.append((names[index], "muestra sistematica"))
    for method in ("hull", "close_1pct", "close_3pct"):
        for name in sorted(
            by_image,
            key=lambda n: by_image[n][method]["area"] / by_image[n]["external"]["area"],
            reverse=True,
        )[:3]:
            selected.append((name, f"mayor expansion: {method}"))
        for name in sorted(
            by_image, key=lambda n: by_image[n][method]["sam_retention"]
        )[:3]:
            selected.append((name, f"menor retencion: {method}"))
    for name in sorted(
        by_image, key=lambda n: by_image[n]["close_3pct"]["windows_lost"], reverse=True
    )[:3]:
        selected.append((name, "ventanas perdidas: close_3pct"))
    unique = {}
    for name, reason in selected:
        unique.setdefault(name, reason)
    names = list(unique)
    manifest = []
    panel_dir = args.output / "review"
    panel_dir.mkdir(exist_ok=True)
    for offset in range(0, len(names), 4):
        group = names[offset : offset + 4]
        canvas = Image.new("RGB", (2500, 55 + len(group) * 420), "#f4f4f4")
        draw = ImageDraw.Draw(canvas)
        for col, method in enumerate(("sam", *METHODS)):
            draw.text((col * 500 + 12, 12), TITLES[method], font=font(19), fill="black")
        for index, name in enumerate(group):
            record = by_image[name]["sam"]
            tower = record["tower"]
            photo = photos[(tower, Path(name).stem)]
            bgr = cv2.imread(
                str(photo), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
            )
            sam = cv2.imread(str(args.masks / name), cv2.IMREAD_GRAYSCALE) > 0
            height, width = sam.shape
            scale = min(480 / width, 330 / height)
            size = (round(width * scale), round(height * scale))
            rgb = cv2.cvtColor(cv2.resize(bgr, size), cv2.COLOR_BGR2RGB)
            sam_small = cv2.resize(
                sam.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST
            ).astype(bool)
            y = 100 + index * 420
            draw.text(
                (12, y - 40),
                f"{tower} | {Path(name).name} | {unique[name]}",
                font=font(17),
                fill="black",
            )
            for col, method in enumerate(("sam", *METHODS)):
                row = by_image[name][method]
                mask_path = (
                    args.masks / name
                    if method == "sam"
                    else args.output / method / "masks" / name
                )
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
                small = cv2.resize(
                    mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST
                )
                output = rgb.astype(float).copy()
                output[sam_small] = (
                    output[sam_small] * 0.82 + np.array([20, 230, 110]) * 0.18
                )
                added = small.astype(bool) & ~sam_small
                lost = sam_small & ~small.astype(bool)
                output[added] = output[added] * 0.45 + np.array([255, 145, 20]) * 0.55
                output[lost] = output[lost] * 0.3 + np.array([255, 0, 190]) * 0.7
                output = output.astype(np.uint8)
                cv2.drawContours(output, contours_of(small), -1, (255, 235, 30), 1)
                x = col * 500 + (500 - size[0]) // 2
                canvas.paste(Image.fromarray(output), (x, y))
                caption = f"area {row['area_ratio']:.2f}x | SAM {row['sam_retention']:.2%} | ventanas {row['windows']}"
                draw.text(
                    (col * 500 + 8, y + 338), caption, font=font(16), fill="black"
                )
                draw.text(
                    (col * 500 + 8, y + 360),
                    f"vertices {row['vertices']} | poligonos {row['polygons']}",
                    font=font(16),
                    fill="black",
                )
            manifest.append(
                {
                    "mask": name,
                    "reason": unique[name],
                    "page": offset // 4 + 1,
                    "row": index + 1,
                }
            )
        canvas.save(panel_dir / f"comparison_{offset // 4 + 1:02d}.jpg", quality=93)
    (panel_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--masks", type=Path, default=ROOT / "data/annotations/segmentation/masks"
    )
    parser.add_argument("--images", type=Path, default=ROOT / "data/raw")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts/segmentation/sam_outline_evaluation",
    )
    parser.add_argument("--limit-per-tower", type=int, default=0)
    parser.add_argument(
        "--export-existing-labels",
        choices=METHODS,
        help="Export simplified YOLO TXT from a completed comparison, without repeating it.",
    )
    args = parser.parse_args()
    if args.export_existing_labels:
        cv2.setNumThreads(2)
        export_existing_labels(args)
        return
    args.towers = [t for split in ("train", "val") for t in SPLIT_TOWERS[split]]
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"La salida debe ser nueva o vacia: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    cfg = load_config(ROOT / "config/crops/config.yaml")
    cropper = Cropper()
    annotations = load_annotations(
        ROOT / cfg["metadata_path"], ROOT / cfg["review_path"]
    )
    photos = photo_index(args.images, args.towers)
    split_for = {t: split for split in ("train", "val") for t in SPLIT_TOWERS[split]}
    paths = []
    for tower in args.towers:
        group = sorted((args.masks / tower).glob("*.png"))
        if args.limit_per_tower:
            group = [
                group[i]
                for i in np.linspace(
                    0, len(group) - 1, min(len(group), args.limit_per_tower), dtype=int
                )
            ]
        paths.extend(group)
    started = time.perf_counter()
    rows = []
    for index, path in enumerate(paths):
        relative = path.relative_to(args.masks)
        photo = photos.get((path.parent.name, path.stem))
        if photo is None:
            raise FileNotFoundError(f"No se encontro foto para {path}")
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Mascara ilegible: {path}")
        mask = (mask > 0).astype(np.uint8)
        with Image.open(photo) as im:
            if im.size != (mask.shape[1], mask.shape[0]):
                raise ValueError(f"Dimensiones distintas: {path}, {photo}")
        base_plan = cropper.plan(mask.shape, mask)
        base_keys = window_keys(base_plan)
        annotation = annotations.get(photo.relative_to(args.images).as_posix())
        total_boxes, _ = box_coverage(annotation, base_plan.windows, cfg["training"])
        base_area = int(mask.sum())
        if base_area == 0:
            raise ValueError(f"Mascara SAM vacia: {path}")
        base_contours = [c for c in contours_of(mask) if len(c) >= 3]
        identity = {
            "mask": str(relative),
            "image": str(photo.relative_to(args.images)),
            "tower": path.parent.name,
            "split": split_for[path.parent.name],
            "width": mask.shape[1],
            "height": mask.shape[0],
            "sam_area": base_area,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "reviewed": annotation is not None
            and annotation.get("status") == "reviewed",
        }
        last = time.perf_counter()
        variants = iter(candidates(mask))
        for method in ("sam", *METHODS):
            if method == "sam":
                variant, vertices, polygons, kernel_size, epsilon = (
                    mask,
                    sum(map(len, base_contours)),
                    len(base_contours),
                    0,
                    0.0,
                )
                plan = base_plan
            else:
                actual, variant, vertices, polygons, kernel_size, epsilon = next(
                    variants
                )
                assert actual == method
                assert variant.shape == mask.shape and variant.dtype == np.uint8
                assert variant.max() <= 1 and variant.any(), (path, method)
                destination = args.output / method / "masks" / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(destination), variant * 255):
                    raise OSError(f"No se pudo escribir: {destination}")
                plan = cropper.plan(mask.shape, variant)
            _, covered = box_coverage(annotation, plan.windows, cfg["training"])
            keys = window_keys(plan)
            intersection = int(np.count_nonzero(variant & mask))
            area = int(variant.sum())
            rows.append(
                {
                    **identity,
                    "method": method,
                    "area": area,
                    "intersection": intersection,
                    "area_ratio": area / base_area,
                    "sam_retention": intersection / base_area,
                    "added_fraction": (area - intersection) / mask.size,
                    "vertices": vertices,
                    "polygons": polygons,
                    "kernel_px": kernel_size,
                    "epsilon_px": epsilon,
                    "windows": len(keys),
                    "grid_windows": plan.total_windows,
                    "windows_added": len(keys - base_keys),
                    "windows_lost": len(base_keys - keys),
                    "windows_changed": keys != base_keys,
                    "reviewed_boxes": total_boxes,
                    "boxes_covered": covered,
                    "seconds": time.perf_counter() - last,
                }
            )
            last = time.perf_counter()
        if (index + 1) % 10 == 0 or index + 1 == len(paths):
            print(
                f"{index + 1}/{len(paths)} | {path.parent.name} | {time.perf_counter() - started:.1f}s",
                flush=True,
            )
    with (args.output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    settings = {
        "towers": args.towers,
        "test_excluded": SPLIT_TOWERS["test"],
        "native_resolution": True,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "crop_config": cfg,
        "close_fractions": [0.01, 0.03],
        "epsilon_diagonal_fraction": 0.002,
        "hull_min_contour_area_px": 100,
        "close_min_component_area_px": 100,
        "empty_masks": "raise",
        "metrics_reference": "SAM originals, not independently annotated silhouettes",
        "crop_metric": "SAHI selection before train rejection, extra windows and negative sampling",
        "box_metric": "reviewed boxes with >= min_area_keep and min_side in at least one selected window",
    }
    (args.output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(json.dumps(summary["all"], indent=2), flush=True)
    review_panels(rows, args, photos)
    print(f"Finished: {args.output} | {time.perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
