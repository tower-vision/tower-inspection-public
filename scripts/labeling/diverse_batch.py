"""Genera variantes verificadas de pérdida de recubrimiento para Center Voting."""

import argparse
import hashlib
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from config.dataset import EXCLUDED_TOWERS
from scripts.labeling.centers import DEFAULT_METADATA, ROOT, CenterStore, image_key
from src.cropping.structure import load_structure_mask, prepare_mask
from src.labeling.centers import damage_styles, storage, synthetic
from src.labeling.centers.tiled_tiff import TiledTiff
from src.preprocessing.center_detection.split import load_center_regions

MATHI = ROOT / "data/annotations/center_detection/relabel_mathi"
MASKS = ROOT / "data/annotations/segmentation/masks"
FAMILIES = tuple(damage_styles.STYLES_BY_KIND)
PAINTS = ("red", "white")


def reviewed_train(store):
    return [
        r
        for r in store.read_visible()
        if r["split"] == "train"
        and r["status"] == "reviewed"
        and r["tower_id"] not in EXCLUDED_TOWERS
    ]


def photo_and_silhouette(store, record, masks):
    path = store.image_path(record)
    with Image.open(path) as image:
        photo = image.convert("RGB")
    if photo.size != (record["width"], record["height"]):
        raise ValueError(f"Dimensiones inconsistentes: {path}")
    mask, state = prepare_mask(
        load_structure_mask(path, masks, record["tower_id"]),
        (photo.height, photo.width),
    )
    if state != "ok":
        raise ValueError(f"Máscara {state}: {path}")
    return photo, mask


def paint_masks(photo, silhouette, tower, white_anchors):
    """Interseca pintura con la máscara y aparta colores de fondo frecuentes."""
    red, green, blue = np.asarray(photo).transpose(2, 0, 1).astype(np.int16)
    if tower == "T04":
        warm = (
            (red >= 76)
            & (red - green >= 13)
            & (red - blue >= 4)
            & (red - blue <= 48)
            & (blue - green >= 1)
        )
        cold = (
            (red >= 114)
            & (blue - red >= 9)
            & (blue - red <= 57)
            & (green - red >= 4)
            & (blue - green <= 32)
        )
    else:
        warm = (
            (red >= 97)
            & (red - green >= 38)
            & (red - blue >= 44)
            & (red - green <= 100)
            & (green - blue <= 17)
            & (blue - green <= 24)
        )
        cold = (
            (red >= 148)
            & (green >= 151)
            & (blue >= 157)
            & (blue - red >= -9)
            & (blue - red <= 43)
            & (blue - green >= -7)
            & (blue - green <= 25)
        )
    interior = cv2.erode(silhouette, np.ones((5, 5), dtype=np.uint8))
    masks = [
        cv2.erode((paint & interior).astype(np.uint8), np.ones((3, 3), dtype=np.uint8))
        for paint in (warm, cold)
    ]
    # Los techos también son claros o azulados. Para ese color se exige
    # continuidad con una marca sobre el metal inspeccionada en el lote ampliado.
    white = masks[1]
    vetted = [(x, y) for x, y in white_anchors if white[y, x]]
    if not vetted:
        white.fill(0)
    else:
        band = np.zeros_like(white)
        for x, y in vetted:
            cv2.circle(band, (x, y), 39, 1, -1)
        _, labels = cv2.connectedComponents(white & band, connectivity=8)
        accepted = {int(labels[y, x]) for x, y in vetted} - {0}
        masks[1] = np.isin(labels, list(accepted)).astype(np.uint8)
    return masks


def prior_anchors(brush):
    """Las marcas blancas inspeccionadas aportan puntos de apoyo locales."""
    anchors = {}
    for row in synthetic.batch_rows(brush / "expanded_200"):
        for surface, centers in zip(
            row.get("painted_surfaces", []), row.get("stroke_centers", [])
        ):
            if surface == "white":
                anchors.setdefault(synthetic.batch_key(row), set()).update(
                    map(tuple, centers)
                )
    return anchors


def geometry(rng, anchor, kind, attempt, scarce):
    compact = attempt >= 210 or (scarce and attempt >= 55)
    narrow = attempt >= 90 or scarce
    width = int(rng.integers(10, 16 if compact else 23 if narrow else 38))
    angle = rng.uniform(0, math.tau)
    axis = np.array([math.cos(angle), math.sin(angle)])
    normal = np.array([-axis[1], axis[0]])
    if kind == "scratch":
        length = int(
            rng.integers(10, 25)
            if compact
            else rng.integers(19, 56)
            if narrow
            else rng.integers(24, 163)
        )
        parameter = np.linspace(-1.0, 1.0, max(4, length // 8))
        bend = float(rng.choice([0, rng.uniform(-0.21, 0.21)]))
        path = anchor + np.outer(length * 0.5 * parameter, axis)
        path += np.outer(length * bend * (1 - parameter**2), normal)
    elif not compact and rng.random() < 0.48:
        length = rng.uniform(width * 0.22, width * (0.82 if narrow else 1.54))
        path = np.array([anchor - axis * length / 2, anchor + axis * length / 2])
    else:
        path = np.array([anchor])
    return width, np.rint(path).astype(int)


def anchor_pools(masks, record):
    centers = np.asarray(
        record["objects"]["center"] + record["objects"].get("ignore", [])
    )
    boxes = record.get("ignore_regions_xyxy", [])
    pools = []
    for paint in masks:
        eligible = paint.copy()
        for x, y in centers:
            cv2.circle(eligible, (int(x), int(y)), 17, 0, -1)
        for x0, y0, x1, y1 in boxes:
            cv2.rectangle(
                eligible, (int(x0), int(y0)), (math.ceil(x1), math.ceil(y1)), 0, -1
            )
        distance = cv2.distanceTransform(eligible, cv2.DIST_L2, 5)
        step = 3 if record["tower_id"] == "T01" else 5
        sampled = distance[::step, ::step]
        yy, xx = np.nonzero((sampled >= 3.5) & (sampled <= 56))
        pools.append((distance, np.column_stack((xx, yy)) * step))
    return pools


def render_variant(photo, pools, record, count, rng):
    result = photo.copy()
    marks, locations, paints, rectangles = [], [], [], []
    reserved = np.zeros((photo.height, photo.width), dtype=np.uint8)
    centers = list(record["objects"]["center"])
    seen = set(map(tuple, centers + record["objects"].get("ignore", [])))
    initial = int(rng.integers(3))
    scarce = sum(len(anchors) for _, anchors in pools) < 1600
    spacing = 22 if scarce else 50
    for i in range(count):
        assigned = None
        kind = FAMILIES[(initial + i) % len(FAMILIES)]
        favor_white = rng.random() < (0.43 if record["tower_id"] == "T04" else 0.24)
        for surface in (int(favor_white), int(not favor_white)):
            support, anchors = pools[surface]
            if not len(anchors):
                continue
            for attempt in range(540 if scarce else 300):
                anchor = anchors[rng.integers(0, len(anchors))]
                cx, cy = anchor
                if reserved[cy, cx]:
                    continue
                width, path = geometry(rng, anchor, kind, attempt, scarce)
                xx, yy = path.T
                if (
                    (xx < 0).any()
                    or (yy < 0).any()
                    or (xx >= photo.width).any()
                    or (yy >= photo.height).any()
                ):
                    continue
                if (support[yy, xx] < 2).any():
                    continue
                options = (
                    ("gray", "black") if surface else ("light_gray", "gray", "black")
                )
                weights = (0.70, 0.30) if surface else (0.54, 0.34, 0.12)
                stroke = synthetic.validate_stroke(
                    {
                        "kind": kind,
                        "width": width,
                        "intensity": int(rng.integers(46, 96)),
                        "seed": int(rng.integers(0, 2**32)),
                        "color": str(rng.choice(options, p=weights)),
                        "points": path.tolist(),
                    },
                    photo.size,
                )
                stroke["style"] = str(rng.choice(damage_styles.STYLES_BY_KIND[kind]))
                patch, (x, y), new_centers = damage_styles.render_stroke(photo, stroke)
                right, bottom = x + patch.width, y + patch.height
                rgba = np.asarray(patch)
                footprint = rgba[:, :, 3] > 0
                if not footprint.any():
                    continue
                if (support[y:bottom, x:right][footprint] < 2).any():
                    continue
                if reserved[y:bottom, x:right][footprint].any():
                    continue
                background = np.asarray(
                    photo.crop((x, y, right, bottom)), dtype=np.float32
                )
                contrast = (
                    np.abs(rgba[:, :, :3] - background).max(axis=2)
                    * rgba[:, :, 3]
                    / 255
                )
                min_pixels = 12 if kind == "pitting" or scarce else 24
                if (contrast >= 12).sum() < min_pixels:
                    continue
                if any(
                    not footprint[py - y, px - x]
                    or contrast[py - y, px - x] < 12
                    or (px, py) in seen
                    for px, py in new_centers
                ):
                    continue
                assigned = (stroke, patch, (x, y), new_centers, surface)
                break
            if assigned is not None:
                break
        if assigned is None:
            if marks:
                # Mantener una densidad realista en perfiles estrechos y conservar
                # el margen completo del último trazo aceptado.
                break
            raise ValueError(
                f"No se encontró metal disponible en {record['file_name']}"
            )
        stroke, patch, (x, y), new_centers, surface = assigned
        result.paste(patch, (x, y), patch.getchannel("A"))
        marks.append(stroke)
        locations.append(new_centers)
        paints.append(PAINTS[surface])
        rectangles.append((x, y, x + patch.width, y + patch.height))
        # Deja la separación entre marcas y evita superponer el soporte RGBA.
        for point in new_centers:
            cv2.circle(reserved, tuple(point), spacing, 1, -1)
        reserved[y : y + patch.height, x : x + patch.width] |= (
            np.asarray(patch.getchannel("A")) > 0
        )
        centers.extend(new_centers)
        seen.update(map(tuple, new_centers))
    return result, rectangles, marks, locations, paints, centers


def plans(rows, total):
    if not rows or total < len(rows):
        raise ValueError("El total debe cubrir todas las fotos revisadas de Train.")
    rng = np.random.default_rng(825163)
    # Se intercalan las fotos para que los primeros N registros también sean variados.
    sequence = np.concatenate(
        [rng.permutation(len(rows)) for _ in range(math.ceil(total / len(rows)))]
    )[:total]
    quantities = np.tile(np.arange(1, 21), math.ceil(total / 20))[:total]
    for start in range(0, total, 20):
        rng.shuffle(quantities[start : start + 20])
    plan = [[] for _ in rows]
    for serial, (i, count) in enumerate(zip(sequence, quantities, strict=True), 1):
        plan[i].append((serial, int(count)))
    return plan


def make_masks(store, original, white_anchors, destination, mask_root):
    photo, silhouette = photo_and_silhouette(store, original, mask_root)
    masks = paint_masks(photo, silhouette, original["tower_id"], white_anchors)
    partition = masks[0] + 2 * masks[1]
    name = f"{original['tower_id']}_{Path(original['file_name']).stem}.png"
    Image.fromarray(partition).save(destination / name, compress_level=2)
    return name


def validate_export(manifest, rows, total):
    prepared = load_center_regions(manifest, "train")
    if len(rows) != total or len(prepared) != total:
        raise ValueError("La cantidad de imágenes exportadas no coincide.")
    if any(
        load_center_regions(manifest, split, required=False)
        for split in ("val", "test")
    ):
        raise ValueError("Las variantes deben pertenecer a Train.")
    distribution = Counter(len(row["strokes"]) for row in rows)
    if not set(distribution).issubset(range(1, 21)):
        raise ValueError("Cada imagen debe tener entre 1 y 20 marcas.")
    return distribution


def generate(store, originals, entries, stage, masks_dir, workers):
    checkpoints = stage / ".checkpoints"
    checkpoints.mkdir(exist_ok=True)

    def process(item):
        original, requests = item
        mask_name = f"{original['tower_id']}_{Path(original['file_name']).stem}.png"
        mask_path = masks_dir / mask_name
        mask_version = hashlib.sha256(mask_path.read_bytes()).hexdigest()
        original_version = storage.version(original)
        checkpoint = checkpoints / mask_name.replace(".png", ".json")
        if checkpoint.is_file():
            previous = json.loads(checkpoint.read_text())
            if (
                previous["mask"] == mask_version
                and previous["source"] == original_version
                and previous["requests"] == [list(pair) for pair in requests]
                and all(
                    (stage / row["file_name"]).is_file() for _, row in previous["rows"]
                )
            ):
                return original["file_name"], previous["rows"]
        with Image.open(store.image_path(original)) as photo:
            photo = photo.convert("RGB")
        with Image.open(mask_path) as packed:
            packed = np.asarray(packed)
        pools = anchor_pools(
            [(packed == code).astype(np.uint8) for code in (1, 2)], original
        )
        settings = []
        with TemporaryDirectory(dir=stage) as temp:
            tiled = TiledTiff(Path(temp) / "base.tif", photo)
            for serial, count in requests:
                rng = np.random.default_rng(20261211 + serial * 613)
                result, boxes, strokes, locations, paints, centers = render_variant(
                    photo, pools, original, count, rng
                )
                filename = f"images/{serial:04d}_{Path(mask_name).stem}.tif"
                temporary = Path(temp) / "variant.tif"
                tiled.write_variant(temporary, result, boxes)
                with Image.open(temporary) as decoded:
                    if not np.array_equal(np.asarray(decoded), np.asarray(result)):
                        raise ValueError(
                            f"Error en verificación sin pérdida: {filename}"
                        )
                temporary.replace(stage / filename)
                row = {
                    "tower_id": original["tower_id"],
                    "split": "train",
                    "width": photo.width,
                    "height": photo.height,
                    "file_name": filename,
                    "image_root": ".",
                    "source": "synthetic",
                    "center_source": "synthetic_brush",
                    "source_file_name": original["file_name"],
                    "source_version": original_version,
                    "objects": {**original["objects"], "center": centers},
                    "strokes": strokes,
                    "stroke_centers": locations,
                    "painted_surfaces": paints,
                    "synthetic_collection": "diverse_3000",
                    "metal_mask": f"metal_masks/{mask_name}",
                }
                if "ignore_regions_xyxy" in original:
                    row["ignore_regions_xyxy"] = original["ignore_regions_xyxy"]
                settings.append((serial, row))
        storage.atomic_write(
            checkpoint,
            json.dumps(
                {
                    "mask": mask_version,
                    "source": original_version,
                    "requests": requests,
                    "rows": settings,
                }
            ),
        )
        return original["file_name"], settings

    (stage / "images").mkdir(exist_ok=True)
    indexed = []
    goal = sum(map(len, entries))
    errors = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = [
            pool.submit(process, item) for item in zip(originals, entries, strict=True)
        ]
        for future in as_completed(pending):
            try:
                name, group = future.result()
            except ValueError as error:
                errors.append(str(error))
                print(error, flush=True)
                continue
            indexed.extend(group)
            print(f"{len(indexed)}/{goal} · {name}", flush=True)
    if errors:
        raise ValueError("\n".join(errors))
    return [row for _, row in sorted(indexed, key=lambda entry: entry[0])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=MATHI)
    parser.add_argument("--masks", type=Path, default=MASKS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--total", type=int, default=3000)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--survey-only", action="store_true")
    args = parser.parse_args()
    folder = args.review.resolve()
    store = CenterStore(
        folder / DEFAULT_METADATA.name,
        ROOT / "data/raw",
        state_dir=folder,
        reference_metadata=DEFAULT_METADATA,
    )
    originals = reviewed_train(store)
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    stage = args.output
    manifest = stage / synthetic.MANIFEST_NAME
    if manifest.exists():
        raise FileExistsError(f"Ya hay un lote publicado en {stage}.")
    masks = stage / "metal_masks"
    masks.mkdir(exist_ok=True)
    anchors = prior_anchors(folder / "synthetic_brush")
    for original in originals:
        name = f"{original['tower_id']}_{Path(original['file_name']).stem}.png"
        if not (masks / name).exists():
            make_masks(
                store,
                original,
                sorted(anchors.get(image_key(original), [])),
                masks,
                args.masks,
            )
    if args.survey_only:
        print(f"{len(originals)} máscaras de metal en {masks}", flush=True)
        return
    rows = generate(
        store, originals, plans(originals, args.total), stage, masks, args.workers
    )
    staged = stage / ".metadata_center.jsonl"
    synthetic._publish(staged, rows)
    distribution = validate_export(staged, rows, args.total)
    with storage.file_lock(store.lock_path):
        store.recover_transaction()
        latest = {image_key(row): row for row in store.read_records()}
        if any(latest[image_key(row)] != row for row in originals):
            raise ValueError(
                "Las anotaciones revisadas cambiaron durante la generación."
            )
        staged.replace(manifest)
    print(
        f"{len(rows)} variantes · {len(originals)} fotos · {dict(sorted(distribution.items()))}"
    )


if __name__ == "__main__":
    main()
