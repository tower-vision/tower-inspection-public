"""Genera variantes con raspones para las fotos revisadas."""

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from config.dataset import CENTER_METADATA
from scripts.labeling.centers import DEFAULT_REVIEWER, ROOT, CenterStore, image_key
from src.cropping.structure import load_structure_mask
from src.labeling.centers import storage, synthetic


def painted_surfaces(photo, mask, bright_threshold):
    """Busca pintura roja primero, porque la máscara rellena incluye huecos."""
    scale = min(1, 2500 / max(photo.size))
    size = tuple(round(side * scale) for side in photo.size)
    r, g, b = np.asarray(photo.resize(size, Image.Resampling.BILINEAR)).transpose(
        2, 0, 1
    )
    largest = np.maximum(np.maximum(r, g), b)
    smallest = np.minimum(np.minimum(r, g), b)
    white = (smallest >= bright_threshold) & (largest - smallest <= 36)
    red = (r >= 105) & (r.astype(np.int16) - np.maximum(g, b) >= 26)
    structure = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) > 0
    return [
        cv2.distanceTransform((paint & structure).astype(np.uint8), cv2.DIST_L2, 5)
        for paint in (red, white)
    ], scale


def scratch_strokes(photo, mask, record):
    rng = np.random.default_rng(int(storage.version(record)[:16], 16))
    closeup = record["tower_id"] == "T05"
    distances, scale = painted_surfaces(photo, mask, 125 if closeup else 155)
    surfaces = []
    for color, distance in enumerate(distances):
        sampled = distance[::3, ::3]
        candidate = sampled >= 4 * scale
        if color == 1 and not closeup:
            candidate &= sampled <= 34 * scale
        oy, ox = np.nonzero(candidate)
        if len(ox):
            surfaces.append((distance, np.column_stack((ox, oy)) * 3 / scale))
    if not surfaces:
        raise ValueError("No se encontró pintura visible dentro de la máscara.")
    objects = record["objects"]
    occupied = np.asarray(objects["center"] + objects.get("ignore", [])).reshape(-1, 2)
    boxes = np.asarray(record.get("ignore_regions_xyxy", [])).reshape(-1, 4)
    strokes = []
    count = int(rng.integers(4, 9))
    shapes = rng.permutation(4)
    for number in range(count):
        shape = int(shapes[number % 4])
        for attempt in range(1500 * len(surfaces)):
            distance, anchors = surfaces[attempt // 1500]
            narrow = attempt % 1500 >= 420
            width = int(rng.integers(10, 14 if narrow else 26))
            length = int(rng.integers(20 if narrow else 30, 48 if narrow else 150))
            t = np.linspace(-1, 1, max(15, length // 2))
            amplitude = rng.uniform(0.07, 0.19) * length * (0.4 if narrow else 1)
            cross = (
                np.zeros_like(t),
                t**2 * amplitude,
                np.sin(t * np.pi) * amplitude,
                np.abs(t + 0.22) * amplitude,
            )[shape]
            template = np.stack((t * length / 2, cross), axis=-1)
            anchor = anchors[rng.integers(len(anchors))]
            angle = rng.uniform(0, math.tau)
            rotation = [
                [math.cos(angle), -math.sin(angle)],
                [math.sin(angle), math.cos(angle)],
            ]
            points = np.rint(template @ rotation + anchor).astype(int)
            coords = np.rint(points * scale).astype(int)
            xs, ys = coords.T
            if (
                xs.min() < 0
                or ys.min() < 0
                or xs.max() >= distance.shape[1]
                or ys.max() >= distance.shape[0]
            ):
                continue
            margin = width * 0.33 + 1 if narrow else width * 0.50 + 2
            if not (distance[ys, xs] >= margin * scale).all():
                continue
            if (
                len(occupied)
                and (
                    np.linalg.norm(points[:, None] - occupied, axis=-1) < width + 22
                ).any()
            ):
                continue
            if (
                len(boxes)
                and (
                    (points[:, None] >= boxes[:, :2] - width)
                    & (points[:, None] <= boxes[:, 2:] + width)
                )
                .all(axis=2)
                .any()
            ):
                continue
            strokes.append(
                {
                    "kind": "scratch",
                    "width": width,
                    "intensity": int(rng.integers(70, 91)),
                    "seed": int(rng.integers(0, 2**32)),
                    "points": points.tolist(),
                }
            )
            occupied = np.concatenate((occupied, points))
            break
        else:
            raise ValueError(
                f"Solo se encontraron {len(strokes)} lugares adecuados para {count} raspones."
            )
    return strokes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--annotations", "--relabel-mathi",
        type=Path,
        default=CENTER_METADATA.parent,
        help="Carpeta del manifiesto y el estado de revisión.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Carpeta de salida alternativa para revisar el lote.",
    )
    args = parser.parse_args()
    folder = args.annotations.resolve()
    masks = ROOT / "data/annotations/segmentation/masks"
    store = CenterStore(
        folder / CENTER_METADATA.name,
        ROOT / "data/raw",
        reviewer=DEFAULT_REVIEWER,
    )
    directory = args.output or folder / "synthetic_brush" / synthetic.BATCH_FOLDER
    existing = {synthetic.batch_key(row) for row in synthetic.batch_rows(directory)}
    reviewed = [row for row in store.read_visible() if row["status"] == "reviewed"]
    errors = []
    for position, row in enumerate(reviewed, 1):
        if image_key(row) in existing:
            continue
        image_path = store.image_path(row)
        try:
            mask = load_structure_mask(image_path, masks, row["tower_id"])
            if mask is None:
                raise ValueError("No se encontró una máscara de estructura.")
            with Image.open(image_path) as original:
                strokes = scratch_strokes(original.convert("RGB"), mask, row)
            synthetic.add_to_batch(directory, image_path, row, strokes)
            print(
                f"{position}/{len(reviewed)} · {row['file_name']} · {len(strokes)} raspones",
                flush=True,
            )
        except (ValueError, OSError) as error:
            errors.append(f"{row['file_name']}: {error}")
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    print(f"{len(reviewed)} fotos revisadas · {directory / synthetic.MANIFEST_NAME}")


if __name__ == "__main__":
    main()
