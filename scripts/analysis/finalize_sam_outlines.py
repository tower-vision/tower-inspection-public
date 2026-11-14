"""Finalize per-image foreground tower outlines with an auditable selection manifest.

The inventory stage builds visual contact sheets for every image. The process
stage applies foreground overrides and chooses among bounded outline candidates.
Original SAM masks and photographs are never overwritten.
"""

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.analysis.evaluate_sam_outlines import photo_index


def font(size):
    return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", size)


def components(mask):
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    ids = sorted(range(1, len(stats)), key=lambda i: -int(stats[i, 4]))
    valid = [i for i in ids if stats[i, 4] >= 100]
    if not valid:
        raise ValueError("No hay componentes de al menos 100 pixeles.")
    main = valid[0]
    x, y, width, height, _ = map(int, stats[main])
    margin = max(32, 0.035 * math.hypot(*mask.shape))
    keep = []
    for index in valid:
        left, top, w, h, _ = map(int, stats[index])
        dx = max(x - (left + w), left - (x + width), 0)
        dy = max(y - (top + h), top - (y + height), 0)
        if math.hypot(dx, dy) <= margin:
            keep.append(index)
    info = [
        {
            "id": index,
            "bbox": stats[index, :4].tolist(),
            "area": int(stats[index, 4]),
            "centroid": centers[index].tolist(),
            "keep": index in keep,
        }
        for index in valid
    ]
    return labels, info, main, keep


def thumbnail(photo, mask, keep_mask, width=312, height=220):
    bgr = cv2.imread(str(photo), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if bgr is None or bgr.shape[:2] != mask.shape:
        raise ValueError(f"Foto incompatible: {photo}")
    scale = min(width / mask.shape[1], height / mask.shape[0])
    size = (max(1, round(mask.shape[1] * scale)), max(1, round(mask.shape[0] * scale)))
    rgb = cv2.cvtColor(cv2.resize(bgr, size), cv2.COLOR_BGR2RGB)
    original = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST).astype(bool)
    selected = cv2.resize(keep_mask, size, interpolation=cv2.INTER_NEAREST)
    output = rgb.astype(float)
    output[selected > 0] = output[selected > 0] * 0.82 + np.array([20, 230, 120]) * 0.18
    removed = original & ~(selected > 0)
    output[removed] = output[removed] * 0.3 + np.array([255, 30, 130]) * 0.7
    output = output.astype(np.uint8)
    contours = cv2.findContours(selected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(output, contours, -1, (255, 235, 20), 1)
    canvas = Image.new("RGB", (width, height), "#eeeeee")
    canvas.paste(
        Image.fromarray(output), ((width - size[0]) // 2, (height - size[1]) // 2)
    )
    return canvas


def inventory(args):
    output = args.review / "inventory"
    output.mkdir(parents=True, exist_ok=True)
    towers = sorted(p.name for p in args.source.iterdir() if p.is_dir())
    photos = photo_index(args.images, towers)
    paths = [p for t in towers for p in sorted((args.source / t).glob("*.png"))]
    records = []
    started = time.perf_counter()
    canvas = None
    draw = None
    for number, path in enumerate(paths, 1):
        relative = path.relative_to(args.source)
        mask = (cv2.imread(str(path), 0) > 0).astype(np.uint8)
        labels, info, main, keep = components(mask)
        keep_mask = np.isin(labels, keep).astype(np.uint8)
        photo = photos[(path.parent.name, path.stem)]
        record = {
            "index": number,
            "mask": str(relative),
            "photo": str(photo.relative_to(args.images)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "shape": list(mask.shape),
            "components": info,
            "main_component": main,
            "keep_components": keep,
            "removed_area": int(mask.sum()) - int(keep_mask.sum()),
            "removed_fraction": 1 - int(keep_mask.sum()) / int(mask.sum()),
            "review_page": (number - 1) // 24 + 1,
        }
        records.append(record)
        slot = (number - 1) % 24
        if slot == 0:
            canvas = Image.new("RGB", (1920, 1165), "white")
            draw = ImageDraw.Draw(canvas)
            draw.text(
                (10, 8),
                "TORRE DEL FRENTE | amarillo: seleccion | magenta: propuesta de descarte",
                font=font(21),
                fill="black",
            )
        x, y = (slot % 6) * 320 + 4, 43 + (slot // 6) * 278
        canvas.paste(thumbnail(photo, mask, keep_mask), (x, y))
        caption = (
            f"#{number:03d} {path.parent.name} | fuera {record['removed_fraction']:.1%}"
        )
        draw.text((x, y + 222), caption, font=font(17), fill="black")
        draw.text((x, y + 243), path.name[-32:], font=font(12), fill="black")
        if slot == 23 or number == len(paths):
            canvas.save(output / f"page_{record['review_page']:02d}.jpg", quality=94)
        if number % 30 == 0 or number == len(paths):
            print(
                f"Inventario {number}/{len(paths)} | {time.perf_counter() - started:.1f}s",
                flush=True,
            )
    (args.review / "inventory.json").write_text(json.dumps(records, indent=2) + "\n")
    flagged = [r for r in records if r["removed_fraction"] > 0.005]
    (args.review / "foreground_flags.json").write_text(
        json.dumps(flagged, indent=2) + "\n"
    )
    print(f"Inventario listo; {len(flagged)} imagenes con >0.5% descartado", flush=True)


def fill(contours, shape):
    result = np.zeros(shape, np.uint8)
    for contour in contours:
        if len(contour) >= 3:
            cv2.fillPoly(result, [contour], 1)
    return result


def outer(mask):
    return cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]


def simplify(candidate, foreground, initial_epsilon):
    contours = [c for c in outer(candidate) if len(c) >= 3]
    epsilon = initial_epsilon
    foreground_area = int(foreground.sum())
    for _ in range(7):
        polygons = []
        for contour in contours:
            points = cv2.approxPolyDP(contour, epsilon, True)
            polygons.append(points if len(points) >= 3 else contour)
        raster = fill(polygons, candidate.shape)
        retention = int(np.count_nonzero(raster & foreground)) / foreground_area
        if retention >= 0.995:
            return raster, polygons, epsilon, retention
        epsilon /= 2
    # Exact external contours provide a final fallback for unusually thin objects.
    raster = fill(contours, candidate.shape)
    retention = int(np.count_nonzero(raster & foreground)) / foreground_area
    return raster, contours, 0.0, retention


def choose_outline(foreground, image_shape, preferred=None):
    contours = outer(foreground)
    exterior = fill(contours, foreground.shape)
    base_area = int(exterior.sum())
    initial_epsilon = max(1.0, 0.002 * math.hypot(*image_shape))
    candidates = {}
    for method in ("outline", "close_1pct", "close_3pct", "hull"):
        if method == "outline":
            candidate, kernel_size = exterior, 0
        elif method == "hull":
            candidate = fill(
                [cv2.convexHull(np.concatenate(contours))], foreground.shape
            )
            kernel_size = 0
        else:
            fraction = 0.01 if method == "close_1pct" else 0.03
            kernel_size = max(3, round(min(image_shape) * fraction) | 1)
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
            )
            closed = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel)
            candidate = fill(outer(closed), foreground.shape)
        raster, polygons, epsilon, retention = simplify(
            candidate, foreground, initial_epsilon
        )
        ratio = int(raster.sum()) / base_area
        vertices = sum(map(len, polygons))
        eligible = retention >= 0.995 and ratio <= 1.20
        if method == "hull":
            eligible = eligible and ratio <= 1.04
        score = (
            math.log1p(vertices)
            + 0.65 * math.log1p(len(polygons))
            + 12 * max(0.0, ratio - 1.0)
            + 40 * (1 - retention)
        )
        candidates[method] = {
            "raster": raster,
            "polygons": polygons,
            "metrics": {
                "method": method,
                "area_ratio_to_exterior": ratio,
                "foreground_retention": retention,
                "vertices": vertices,
                "polygons": len(polygons),
                "epsilon_px": epsilon,
                "kernel_px": kernel_size,
                "eligible": eligible,
                "score": score,
            },
        }
    if preferred:
        if preferred not in candidates:
            raise ValueError(f"Metodo no admitido: {preferred}")
        chosen = candidates[preferred]
        if chosen["metrics"]["foreground_retention"] < 0.995:
            raise ValueError("La seleccion manual no conserva suficiente estructura.")
    else:
        valid = [c for c in candidates.values() if c["metrics"]["eligible"]]
        if not valid:
            raise ValueError("Ninguna variante conserva suficiente estructura.")
        chosen = min(valid, key=lambda c: c["metrics"]["score"])
    return chosen, [c["metrics"] for c in candidates.values()]


def process(args):
    records = json.loads((args.review / "inventory.json").read_text())
    overrides = (
        json.loads(args.overrides.read_text())
        if args.overrides.is_file()
        else {"images": {}}
    )
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"La salida debe ser nueva o vacia: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    metrics = []
    counts = Counter()
    started = time.perf_counter()
    preview_dir = args.review / "final"
    preview_dir.mkdir(exist_ok=True)
    for number, record in enumerate(records, 1):
        relative = Path(record["mask"])
        source = args.source / relative
        if hashlib.sha256(source.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Cambio la fuente: {source}")
        original = (cv2.imread(str(source), 0) > 0).astype(np.uint8)
        labels, info, _, _ = components(original)
        override = overrides["images"].get(record["mask"], {})
        if override.get("sha256", record["sha256"]) != record["sha256"]:
            raise ValueError(f"Override de otra version: {source}")
        # Visual review decides remote components; distance alone is not depth.
        keep = override.get("keep_components", [c["id"] for c in info])
        keep = [i for i in keep if i not in override.get("remove_components", [])]
        valid_ids = {c["id"] for c in info}
        if not keep or not set(keep).issubset(valid_ids):
            raise ValueError(f"Componentes invalidos: {source}")
        foreground = np.isin(labels, keep).astype(np.uint8)
        for polygon in override.get("exclude_polygons", []):
            coords = np.rint(
                np.array(polygon) * [original.shape[1], original.shape[0]]
            ).astype(np.int32)
            cv2.fillPoly(foreground, [coords], 0)
        x, y, width, height = cv2.boundingRect(foreground)
        margin = (max(3, round(min(original.shape) * 0.03) | 1)) + 2
        left, top = max(0, x - margin), max(0, y - margin)
        right, bottom = (
            min(original.shape[1], x + width + margin),
            min(original.shape[0], y + height + margin),
        )
        roi = foreground[top:bottom, left:right]
        chosen, options = choose_outline(roi, original.shape, override.get("method"))
        selected = chosen["metrics"]
        polygons = [
            p + np.array([[[left, top]]], dtype=np.int32) for p in chosen["polygons"]
        ]
        lines = []
        final = np.zeros_like(original)
        for polygon in polygons:
            normalized = polygon.reshape(-1, 2) / [original.shape[1], original.shape[0]]
            line = "0 " + " ".join(f"{v:.8f}" for v in normalized.flat)
            lines.append(line)
            decoded = np.array(line.split()[1:], dtype=float).reshape(-1, 2)
            assert ((decoded >= 0) & (decoded <= 1)).all()
            pixels = np.rint(decoded * [original.shape[1], original.shape[0]]).astype(
                np.int32
            )
            cv2.fillPoly(final, [pixels], 1)
        retention = np.count_nonzero(final & foreground) / int(foreground.sum())
        if retention < 0.995:
            raise ValueError(f"Perdida excesiva de estructura: {relative}")
        mask_out = args.output / "masks" / relative
        label_out = args.output / "labels" / relative.with_suffix(".txt")
        mask_out.parent.mkdir(parents=True, exist_ok=True)
        label_out.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(mask_out), final * 255):
            raise OSError(mask_out)
        label_out.write_text("\n".join(lines) + "\n")
        row = {
            **record,
            "components": [{**c, "keep": c["id"] in keep} for c in info],
            "keep_components": keep,
            "discard_components": sorted(valid_ids - set(keep)),
            "foreground_removed_pixels": int(original.sum()) - int(foreground.sum()),
            "foreground_removed_fraction": 1
            - int(foreground.sum()) / int(original.sum()),
            "removed_area": int(original.sum()) - int(foreground.sum()),
            "removed_fraction": 1 - int(foreground.sum()) / int(original.sum()),
            "selection": selected,
            "candidates": options,
            "selection_reason": override.get(
                "reason",
                "Menor complejidad con retencion >=99.5% y expansion acotada; revision visual de la torre del frente.",
            ),
            "manual_override": bool(override),
            "mask_sha256": hashlib.sha256(mask_out.read_bytes()).hexdigest(),
            "label_sha256": hashlib.sha256(label_out.read_bytes()).hexdigest(),
        }
        results.append(row)
        metrics.append(
            {
                "index": number,
                "tower": relative.parts[0],
                "mask": str(relative),
                **selected,
                "foreground_removed_pixels": row["foreground_removed_pixels"],
                "manual_override": bool(override),
            }
        )
        counts[selected["method"]] += 1
        slot = (number - 1) % 24
        if slot == 0:
            canvas = Image.new("RGB", (1920, 1165), "white")
            draw = ImageDraw.Draw(canvas)
            draw.text(
                (10, 8),
                "CONTORNO FINAL | amarillo: etiqueta | magenta: SAM excluido",
                font=font(21),
                fill="black",
            )
        px, py = (slot % 6) * 320 + 4, 43 + (slot // 6) * 278
        canvas.paste(
            thumbnail(args.images / record["photo"], original, final), (px, py)
        )
        draw.text(
            (px, py + 222),
            f"#{number:03d} {relative.parts[0]} {selected['method']}",
            font=font(16),
            fill="black",
        )
        draw.text(
            (px, py + 243),
            f"{selected['vertices']} puntos | conserva {retention:.2%}",
            font=font(14),
            fill="black",
        )
        if slot == 23 or number == len(records):
            canvas.save(
                preview_dir / f"page_{(number - 1) // 24 + 1:02d}.jpg", quality=94
            )
        if number % 20 == 0 or number == len(records):
            print(
                f"Finalizadas {number}/{len(records)} | {time.perf_counter() - started:.1f}s | {dict(counts)}",
                flush=True,
            )
    manifest = {
        "version": 1,
        "format": "foreground_tower_outlines_v1",
        "source": str(args.source),
        "images": results,
        "selection_parameters": {
            "minimum_foreground_retention": 0.995,
            "max_hull_area_ratio": 1.04,
            "max_other_area_ratio": 1.20,
            "initial_epsilon_diagonal_fraction": 0.002,
        },
        "counts": dict(counts),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with (args.review / "selections.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    print(f"Completadas {len(results)} mascaras y etiquetas: {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("inventory", "process"), required=True)
    parser.add_argument(
        "--source", type=Path, default=ROOT / "data/annotations/segmentation/masks"
    )
    parser.add_argument("--images", type=Path, default=ROOT / "data/raw")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/annotations/segmentation/outline_v1"
    )
    parser.add_argument(
        "--review", type=Path, default=ROOT / "artifacts/segmentation/outline_v1"
    )
    parser.add_argument(
        "--overrides",
        type=Path,
        default=ROOT / "config/segmentation/outline_overrides.json",
    )
    args = parser.parse_args()
    cv2.setNumThreads(2)
    args.review.mkdir(parents=True, exist_ok=True)
    if args.stage == "inventory":
        inventory(args)
    else:
        process(args)


if __name__ == "__main__":
    main()
