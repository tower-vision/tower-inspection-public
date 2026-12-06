"""Pinceles de pérdida de recubrimiento y exportación para Center Voting."""

import json
import math
import random
from bisect import bisect_right
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import storage

PRESETS = {
    "chip": {"label": "Descascarado", "width": 36, "color": (89, 94, 95)},
    "scratch": {"label": "Raspón lineal", "width": 18, "color": (75, 79, 80)},
    "pitting": {"label": "Picado", "width": 40, "color": (68, 71, 68)},
}
BRUSH_COLORS = {
    "black": ("Negro", (24, 25, 26)),
    "gray": ("Gris", None),
    "light_gray": ("Gris claro", (170, 172, 173)),
}
MAX_STROKES = 50
MAX_POINTS = 2000


def validate_stroke(stroke, size):
    kind, width, intensity, seed, points = (
        stroke[key] for key in ("kind", "width", "intensity", "seed", "points")
    )
    if kind not in PRESETS:
        raise ValueError("Elegí un tipo de deterioro.")
    color = stroke.get("color", "gray")
    if not isinstance(color, str) or color not in BRUSH_COLORS:
        raise ValueError("Elegí negro, gris o gris claro para el deterioro.")
    for value, lower, upper in (
        (width, 5, 40),
        (intensity, 20, 100),
        (seed, 0, 2**32 - 1),
    ):
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError("Configuración de pincel inválida.")
    if (
        not isinstance(points, list)
        or not 1 <= len(points) <= MAX_POINTS
        or any(
            not isinstance(point, list)
            or len(point) != 2
            or any(
                type(coord) is not int or not 0 <= coord < limit
                for coord, limit in zip(point, size, strict=True)
            )
            for point in points
        )
    ):
        raise ValueError("El trazo debe tener puntos válidos dentro de la imagen.")
    return {
        "kind": kind,
        "width": width,
        "intensity": intensity,
        "seed": seed,
        "points": points,
        **({"color": color} if color != "gray" else {}),
    }


def stroke_path(points):
    """Interpola por longitud en píxeles, independientemente de la velocidad del cursor."""
    vertices = [points[0]]
    lengths = [0.0]
    for point in points[1:]:
        if step := math.dist(vertices[-1], point):
            vertices.append(point)
            lengths.append(lengths[-1] + step)

    def at(distance):
        i = bisect_right(lengths, distance) - 1
        if i == len(vertices) - 1:
            return tuple(vertices[i])
        fraction = (distance - lengths[i]) / (lengths[i + 1] - lengths[i])
        return tuple(
            a + (b - a) * fraction
            for a, b in zip(vertices[i], vertices[i + 1], strict=True)
        )

    return lengths[-1], at


def render_stroke(source, stroke):
    """Devuelve un parche RGBA, su origen y uno o dos centros sobre el daño visible."""
    kind, width, intensity, seed, points = (
        stroke[key] for key in ("kind", "width", "intensity", "seed", "points")
    )
    length, at = stroke_path(points)
    xs, ys = zip(*points, strict=True)
    margin = width + 3
    left, top = max(0, min(xs) - margin), max(0, min(ys) - margin)
    right = min(source.width, max(xs) + margin + 1)
    bottom = min(source.height, max(ys) + margin + 1)
    if length > 16000 or (right - left) * (bottom - top) > 16_000_000:
        raise ValueError(
            "El trazo abarca demasiada superficie. Dividilo en trazos más cortos."
        )

    rng = random.Random(seed)
    mask = Image.new("L", (right - left, bottom - top))
    draw = ImageDraw.Draw(mask)

    def flake(x, y, radius, aspect=1):
        ring = []
        angle = rng.uniform(0, math.tau)
        for i in range(9):
            theta = angle + i * math.tau / 9
            reach = radius * rng.uniform(0.62, 1.22)
            ring.append(
                (
                    x - left + reach * math.cos(theta),
                    y - top + reach * math.sin(theta) * aspect,
                )
            )
        draw.polygon(ring, fill=255)

    spacing = {"chip": 0.26, "scratch": 0.24, "pitting": 0.77}[kind]
    steps = math.ceil(length / max(2, spacing * width))
    samples = [at(length * i / max(1, steps)) for i in range(steps + 1)]
    if kind == "scratch" and len(samples) > 1:
        line = [(x - left, y - top) for x, y in points]
        draw.line(line, fill=255, width=max(1, round(width * 0.27)), joint="curve")
    for x, y in samples:
        if kind == "chip":
            flake(x, y, width * rng.uniform(0.27, 0.47), rng.uniform(0.65, 1.12))
        elif kind == "scratch":
            flake(x, y, width * rng.uniform(0.13, 0.28))
        else:
            flake(x, y, max(1, width * rng.uniform(0.08, 0.16)))
        for _ in range({"chip": 2, "scratch": 1, "pitting": 7}[kind]):
            angle = rng.uniform(0, math.tau)
            offset = width * rng.uniform(0.13, 0.49)
            radius = max(0.55, width * rng.uniform(0.025, 0.085))
            flake(x + offset * math.cos(angle), y + offset * math.sin(angle), radius)

    x0, y0, x1, y1 = mask.getbbox()
    box = (
        max(0, x0 - 2),
        max(0, y0 - 2),
        min(mask.width, x1 + 2),
        min(mask.height, y1 + 2),
    )
    mask = mask.crop(box)
    left, top = left + box[0], top + box[1]
    binary = np.asarray(mask)
    soft = np.asarray(mask.filter(ImageFilter.GaussianBlur(0.57)))
    py, px = np.nonzero(soft)
    fill = binary[py, px] > 0
    grain = np.random.default_rng(seed)
    scale = max(3, width // 5)
    noise_grid = grain.integers(
        0, 256, (mask.height // scale + 2, mask.width // scale + 2), dtype=np.uint8
    )
    noise = np.asarray(
        Image.fromarray(noise_grid).resize(mask.size, Image.Resampling.BILINEAR)
    )
    tonal = (noise[py, px].astype(np.float32) - 128) * 0.25
    tonal += np.clip(grain.normal(0, 8, size=len(px)), -24, 24)
    original = np.asarray(
        source.crop((left, top, left + mask.width, top + mask.height))
    )[py, px]
    light = original.max(axis=1).astype(np.float32)
    shading = np.clip((light - np.median(light)) * 0.53, -45, 55)
    shading += np.clip((np.median(light) - 160) * 0.28, -34, 24)
    # El recubrimiento roto deja un borde claro y el sustrato conserva la iluminación local.
    rim = np.clip(0.87 - (soft[py, px].astype(np.float32) / 255), 0, 0.45)
    base_color = BRUSH_COLORS[stroke.get("color", "gray")][1] or PRESETS[kind]["color"]
    material = np.asarray(base_color) + (tonal + shading + rim * 125)[:, None]
    color = np.where(fill[:, None], material, original * 0.8 + 34)
    alpha = soft[py, px] * (intensity / 100) * np.clip(0.91 + tonal * 0.004, 0.68, 1)

    rgba = np.zeros((mask.height, mask.width, 4), dtype=np.uint8)
    rgba[py, px, :3] = np.clip(color, 0, 255).astype(np.uint8)
    rgba[py, px, 3] = alpha.round().astype(np.uint8)

    def center_at(distance):
        x, y = at(distance)
        cx, cy = round(x) - left, round(y) - top
        radius = width + 2
        lx, ly = max(0, cx - radius), max(0, cy - radius)
        local = rgba[ly : cy + radius + 1, lx : cx + radius + 1, 3]
        yy, xx = np.nonzero(local >= local.max() * 0.72)
        nearest = np.argmin((xx + lx - cx) ** 2 + (yy + ly - cy) ** 2)
        return [int(xx[nearest]) + lx + left, int(yy[nearest]) + ly + top]

    centers = [center_at(length / 2)]
    if length >= max(64, width * 3):
        pair = [center_at(length * 0.25), center_at(length * 0.75)]
        if math.dist(*pair) >= max(24, width):
            centers = pair
    return Image.fromarray(rgba), (left, top), centers


BATCH_FOLDER = "scratch_batch"
MANIFEST_NAME = "metadata_center.jsonl"


def _variant_name(original, strokes):
    identity = storage.version({"base": storage.version(original), "strokes": strokes})
    return f"images/{identity[:24]}.png"


def _write_variant(directory, image_path, original, strokes, filename):
    size = original["width"], original["height"]
    with Image.open(image_path) as photo:
        if photo.size != size:
            raise ValueError("Las dimensiones no coinciden con el manifiesto.")
        source = photo.convert("RGB")
    result = source.copy()
    centers = list(original["objects"]["center"])
    used = set(map(tuple, centers))
    stroke_centers = []
    for stroke in strokes:
        patch, offset, new_centers = render_stroke(source, stroke)
        result.paste(patch, offset, patch.getchannel("A"))
        stroke_centers.append(new_centers)
        for center in new_centers:
            if tuple(center) not in used:
                centers.append(center)
                used.add(tuple(center))

    destination = directory / filename
    destination.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=".png", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        result.save(temporary, compress_level=2)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)

    row = {
        "tower_id": original["tower_id"],
        "split": original["split"],
        "width": size[0],
        "height": size[1],
        "file_name": filename,
        "image_root": ".",
        "source": "synthetic",
        "center_source": "synthetic_brush",
        "source_file_name": original["file_name"],
        "source_version": storage.version(original),
        "objects": {**original["objects"], "center": centers},
    }
    if "ignore_regions_xyxy" in original:
        row["ignore_regions_xyxy"] = original["ignore_regions_xyxy"]
    return row, stroke_centers


def _publish(manifest, rows):
    storage.atomic_write(
        manifest,
        "".join(
            json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows
        ),
    )


def save_variant(directory, image_path, original, strokes):
    """Publica primero la foto y luego el JSONL, con reintentos idempotentes."""
    if not isinstance(strokes, list) or not 1 <= len(strokes) <= MAX_STROKES:
        raise ValueError(
            f"Agregá entre 1 y {MAX_STROKES} trazos para guardar una variante."
        )
    size = original["width"], original["height"]
    strokes = [validate_stroke(stroke, size) for stroke in strokes]
    filename = _variant_name(original, strokes)
    manifest = directory / MANIFEST_NAME
    directory.mkdir(parents=True, exist_ok=True)
    with storage.file_lock(manifest.with_suffix(".jsonl.lock")):
        rows = storage.read_label_rows(manifest) if manifest.exists() else []
        duplicate = next((row for row in rows if row["file_name"] == filename), None)
        if duplicate is None or not (directory / filename).is_file():
            row, _ = _write_variant(directory, image_path, original, strokes, filename)
            if duplicate is None:
                _publish(manifest, [*rows, row])
    return {
        "file_name": filename,
        "manifest": str(manifest),
        "split": original["split"],
    }


def batch_rows(directory):
    manifest = directory / MANIFEST_NAME
    return storage.read_label_rows(manifest) if manifest.is_file() else []


def batch_key(row):
    return row["tower_id"], row["source_file_name"]


def _batch_row(directory, image_path, original, strokes):
    row, centers = _write_variant(
        directory, image_path, original, strokes, _variant_name(original, strokes)
    )
    row["strokes"] = strokes
    row["stroke_centers"] = centers
    return row


def add_to_batch(directory, image_path, original, strokes):
    """Agrega una única variante por foto base, conservando las ya revisadas."""
    size = original["width"], original["height"]
    strokes = [validate_stroke(stroke, size) for stroke in strokes]
    key = original["tower_id"], original["file_name"]
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / MANIFEST_NAME
    with storage.file_lock(manifest.with_suffix(".jsonl.lock")):
        rows = batch_rows(directory)
        if any(batch_key(row) == key for row in rows):
            return
        row = _batch_row(directory, image_path, original, strokes)
        _publish(manifest, [*rows, row])


def remove_batch_stroke(directory, image_path, original, version, index):
    """Actualiza la variante y sus centros en una misma publicación del manifiesto."""
    key = original["tower_id"], original["file_name"]
    manifest = directory / MANIFEST_NAME
    with storage.file_lock(manifest.with_suffix(".jsonl.lock")):
        rows = batch_rows(directory)
        position = next(
            (i for i, row in enumerate(rows) if batch_key(row) == key), None
        )
        if position is None or storage.version(rows[position]) != version:
            raise storage.ConflictError(
                "El lote cambió en otra sesión. Recargá el visor."
            )
        row = rows[position]
        strokes = row["strokes"]
        if type(index) is not int or not 0 <= index < len(strokes):
            raise ValueError("Raspón inválido.")
        remaining = strokes[:index] + strokes[index + 1 :]
        if remaining:
            rows[position] = _batch_row(directory, image_path, original, remaining)
        else:
            rows.pop(position)
        _publish(manifest, rows)
        return bool(remaining)
