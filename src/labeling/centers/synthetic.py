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


def _scratch_mask(draw, length, at, origin, width, rng):
    """Una estría sigue la dirección del arrastre y pierde presión en sus extremos."""
    count = max(2, math.ceil(length / max(1.0, width * 0.10)) + 1)
    distance = np.linspace(0, length, count)
    axis = np.array([at(d) for d in distance]) - origin
    tangent = np.gradient(axis, axis=0)
    norm = np.maximum(0.01, np.linalg.norm(tangent, axis=1))
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0])) / norm[:, None]
    if length < 1:
        x, y = axis[0]
        radius = max(1, width * rng.uniform(0.12, 0.24))
        draw.ellipse(
            (x - radius, y - radius * 0.65, x + radius, y + radius * 0.65), fill=255
        )
        return

    def profile(spacing, low, high):
        n = max(2, math.ceil(length / spacing) + 1)
        return np.interp(
            distance,
            np.linspace(0, length, n),
            [rng.uniform(low, high) for _ in range(n)],
        )

    ends = np.minimum(
        distance / rng.uniform(0.12, 0.38),
        (length - distance) / rng.uniform(0.12, 0.38),
    )
    taper = 0.09 + 0.91 * np.minimum(ends / length, 1) ** 0.72
    pressure = profile(width * 0.9, 0.48, 1.25) * taper
    breadth = width * rng.uniform(0.12, 0.25) * pressure
    center = axis + normal * (breadth * profile(width * 0.55, -0.35, 0.35))[:, None]

    def ribbon(path, left, right, fill):
        outline = np.vstack(
            (path + normal * left[:, None], (path - normal * right[:, None])[::-1])
        )
        draw.polygon([tuple(p) for p in outline], fill=fill)

    # Una arista arrastra fragmentos de pintura junto a la estría principal.
    if length > width * 1.5:
        side = rng.choice((-1, 1))
        strand = center + normal * (side * (breadth + width * 0.07))[:, None]
        strand_width = width * 0.065 * taper * profile(width * 0.65, -0.8, 1.2)
        start = 0
        for end in range(count + 1):
            if end < count and strand_width[end] > 0.35:
                continue
            if end - start >= 2:
                section = slice(start, end)
                offset = normal[section] * strand_width[section, None]
                outline = np.vstack(
                    (strand[section] + offset, (strand[section] - offset)[::-1])
                )
                draw.polygon([tuple(p) for p in outline], fill=rng.randint(95, 190))
            start = end + 1

    ribbon(
        center,
        breadth * profile(width * 0.19, 0.55, 1.22),
        breadth * profile(width * 0.21, 0.55, 1.22),
        255,
    )


def _texture_field(size, spacing, grain):
    grid = (max(2, math.ceil(size[1] / spacing)), max(2, math.ceil(size[0] / spacing)))
    values = grain.integers(0, 256, grid, dtype=np.uint8)
    return np.asarray(Image.fromarray(values).resize(size, Image.Resampling.BICUBIC))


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

    if kind == "scratch":
        _scratch_mask(draw, length, at, (left, top), width, rng)
    else:
        spacing = width * (0.29 if kind == "chip" else 0.68)
        steps = math.ceil(length / max(2, spacing))
        for i in range(steps + 1):
            x, y = at(length * i / max(1, steps))
            if kind == "chip":
                flake(x, y, width * rng.uniform(0.19, 0.48), rng.uniform(0.59, 1.15))
                fragments = rng.randint(1, 4)
            else:
                flake(x, y, max(1, width * rng.uniform(0.06, 0.16)))
                fragments = rng.randint(3, 10)
            for _ in range(fragments):
                angle = rng.uniform(0, math.tau)
                offset = width * rng.uniform(0.10, 0.47)
                radius = max(0.55, width * rng.uniform(0.025, 0.095))
                flake(
                    x + offset * math.cos(angle), y + offset * math.sin(angle), radius
                )

    x0, y0, x1, y1 = mask.getbbox()
    box = (
        max(0, x0 - 2),
        max(0, y0 - 2),
        min(mask.width, x1 + 2),
        min(mask.height, y1 + 2),
    )
    mask = mask.crop(box)
    left, top = left + box[0], top + box[1]
    photo = source.crop((left, top, left + mask.width, top + mask.height))
    grayscale = photo.convert("L")
    luminance = np.asarray(grayscale, dtype=np.float32)
    ambient = np.asarray(
        grayscale.filter(ImageFilter.GaussianBlur(2.0)), dtype=np.float32
    )
    detail = luminance - ambient
    # La nitidez y el grano del recubrimiento siguen a la óptica de la foto.
    texture = float(np.median(np.abs(detail)))
    blur = float(np.clip(0.80 - 0.08 * texture, 0.45, 0.80))
    soft = np.asarray(mask.filter(ImageFilter.GaussianBlur(blur)))
    py, px = np.nonzero(soft)
    grain = np.random.default_rng(seed)
    wear = _texture_field(mask.size, max(3, width * 0.41), grain)[py, px] / 255.0
    pores = _texture_field(mask.size, max(2, width * 0.14), grain)[py, px] / 255.0
    original = np.asarray(photo)[py, px].astype(np.float32)
    light = ambient[py, px]
    local = np.median(light)
    shading = np.clip((light - local) * 0.65 + (local - 145) * 0.35, -62, 46)
    grain_level = min(4.0, 1.0 + 0.65 * texture)
    tonal = (wear - 0.5) * 28 + (pores - 0.5) * 16 + detail[py, px] * 0.72
    tonal += grain.normal(0, grain_level, len(px))
    # Relieve direccional leve en el límite del sustrato y la pintura.
    upper = soft[np.maximum(0, py - 1), px].astype(np.float32)
    lower = soft[np.minimum(mask.height - 1, py + 1), px].astype(np.float32)
    relief = (lower - upper) / 255 * {"scratch": 7, "chip": 14, "pitting": -10}[kind]
    base_color = BRUSH_COLORS[stroke.get("color", "gray")][1] or PRESETS[kind]["color"]
    color = np.asarray(base_color) + (tonal + shading + relief)[:, None]
    color += (original - light[:, None]) * 0.08
    # Las zonas menos erosionadas dejan ver parte de la pintura entre el metal.
    coverage = np.clip(0.19 + wear * 0.77 + pores * 0.40, 0.24, 1)
    alpha = soft[py, px] * (intensity / 100) * coverage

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
    identity = storage.version(
        {"renderer": 2, "base": storage.version(original), "strokes": strokes}
    )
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
            raise ValueError("Marca de deterioro inválida.")
        remaining = strokes[:index] + strokes[index + 1 :]
        if remaining:
            rows[position] = _batch_row(directory, image_path, original, remaining)
        else:
            rows.pop(position)
        _publish(manifest, rows)
        return bool(remaining)
