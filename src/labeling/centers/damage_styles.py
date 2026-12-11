"""Variantes de desgaste para generar ejemplos de Center Voting con semilla fija."""

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from . import synthetic

STYLES_BY_KIND = {
    "scratch": ("gouge", "parallel_scoring", "scuff"),
    "chip": ("plate_flake", "edge_spall", "sliver"),
    "pitting": ("pinholes", "coalesced_pits", "scattered_pits"),
}
STYLE_FAMILIES = {
    style: kind for kind, styles in STYLES_BY_KIND.items() for style in styles
}

# Dos muestras por píxel conservan las estrías finas sin producir un halo de Lanczos.
_SCALE = 2


def _polygon(draw, points, opacity=255):
    draw.polygon([tuple(p) for p in points * _SCALE], fill=int(opacity))


def _scratch(draw, style, axis, normal, width, rng):
    t = np.linspace(0, 1, len(axis))
    taper = 0.09 + 0.91 * np.sin(np.pi * t) ** rng.uniform(0.35, 0.85)
    thickness = width * rng.uniform(0.055, 0.15)
    if style == "gouge":
        offsets = [0.0]
    elif style == "parallel_scoring":
        count = rng.integers(2, 5)
        offsets = np.linspace(-0.24, 0.24, count) * width
        thickness = max(0.65, thickness * 0.46)
    else:
        count = rng.integers(6, 14)
        offsets = rng.uniform(-0.39, 0.39, count) * width
        thickness = max(0.50, thickness * 0.31)

    for strand, offset in enumerate(offsets):
        pressure = np.interp(t, np.linspace(0, 1, 6), rng.uniform(0.58, 1.30, 6))
        drift = np.interp(t, np.linspace(0, 1, 4), rng.uniform(-1, 1, 4))
        trace = (
            axis
            + normal * (offset * (0.74 + 0.26 * taper) + drift * 0.05 * width)[:, None]
        )
        radius = thickness * pressure * taper
        low, high = 0.0, 1.0
        if strand or style == "scuff":
            low, high = rng.uniform(0, 0.30), rng.uniform(0.68, 1)
        ranges = [(low, high)]
        if style == "scuff" and rng.random() < 0.77:
            gap = rng.uniform(0.33, 0.65)
            ranges = [(low, gap), (gap + rng.uniform(0.04, 0.22), high)]
        for start, end in ranges:
            section = (t >= start) & (t <= end)
            if section.sum() < 2:
                continue
            upper = trace[section] + normal[section] * radius[section, None]
            lower = trace[section] - normal[section] * radius[section, None]
            opacity = rng.integers(155, 246) if style == "scuff" else 252
            _polygon(draw, np.vstack((upper, lower[::-1])), opacity)


def _shard(draw, center, along, across, rx, ry, rng, blocky=False):
    if blocky:
        # Fractura en escalones con una muesca de pintura original en un costado.
        ring = np.array(
            [
                [-1, -0.43],
                [-0.57, -0.95],
                [0.14, -0.78],
                [0.49, -1],
                [1, -0.41],
                [0.69, -0.12],
                [0.84, 0.49],
                [0.22, 0.87],
                [-0.22, 0.68],
                [-0.80, 1],
                [-0.64, 0.44],
                [-1, 0.20],
            ]
        )
        ring *= rng.uniform(0.75, 1.10, (len(ring), 1))
    else:
        vertices = rng.integers(6, 13)
        angles = (np.arange(vertices) + rng.uniform(-0.22, 0.22, vertices)) * (
            math.tau / vertices
        )
        reach = rng.uniform(0.66, 1.13, vertices)
        ring = np.column_stack((np.cos(angles), np.sin(angles))) * reach[:, None]
    _polygon(draw, center + ring[:, :1] * rx * along + ring[:, 1:] * ry * across)


def _chip(draw, style, axis, normal, width, length, rng):
    steps = max(1, math.ceil(length / max(2, width * 0.55)))
    indices = np.linspace(0, len(axis) - 1, steps + 1, dtype=int) if length else [0]
    side = rng.choice((-1, 1))
    for i in indices:
        center, across = axis[i], normal[i]
        along = np.array([across[1], -across[0]])
        if style == "sliver":
            rx, ry = width * rng.uniform(0.35, 0.59), width * rng.uniform(0.07, 0.15)
        elif style == "edge_spall":
            rx, ry = width * rng.uniform(0.22, 0.39), width * rng.uniform(0.09, 0.22)
        else:
            rx, ry = width * rng.uniform(0.30, 0.51), width * rng.uniform(0.23, 0.45)
        _shard(draw, center, along, across, rx, ry, rng, blocky=style == "plate_flake")
        if style == "edge_spall":
            # Escamas desprendidas a distinto nivel a lo largo de una misma arista.
            for _ in range(rng.integers(3, 8)):
                offset = along * rng.uniform(-0.46, 0.46) + across * side * rng.uniform(
                    0.11, 0.38
                )
                _shard(
                    draw,
                    center + width * offset,
                    along,
                    across,
                    width * rng.uniform(0.07, 0.20),
                    width * rng.uniform(0.05, 0.14),
                    rng,
                )
        elif style == "plate_flake" and rng.random() < 0.62:
            offset = along * rng.uniform(-0.26, 0.26) + across * side * ry / width
            _shard(
                draw, center + width * offset, along, across, rx * 0.41, ry * 0.55, rng
            )


def _pits(draw, style, axis, normal, width, length, rng):
    sites = max(1, math.ceil(length / max(3, 0.63 * width)))
    indices = np.linspace(0, len(axis) - 1, sites + 1, dtype=int) if length else [0]
    for i in indices:
        center, across = axis[i], normal[i]
        along = np.array([across[1], -across[0]])
        if style == "pinholes":
            count, spread, radii = rng.integers(10, 23), 0.44, (0.026, 0.064)
        elif style == "coalesced_pits":
            count, spread, radii = rng.integers(5, 12), 0.23, (0.10, 0.21)
        else:
            count, spread, radii = rng.integers(3, 8), 0.49, (0.065, 0.14)
        for pit in range(count):
            angle = rng.uniform(0, math.tau)
            dist = spread * width * math.sqrt(rng.random()) if pit else 0.0
            point = center + dist * (
                along * math.cos(angle) + 0.81 * across * math.sin(angle)
            )
            radius = max(0.76, width * rng.uniform(*radii))
            _shard(
                draw, point, along, across, radius, radius * rng.uniform(0.67, 1), rng
            )


def render_stroke(source, stroke):
    """Devuelve el parche RGBA, su origen y centros en el núcleo visible de la marca."""
    style = stroke.get("style")
    if style is None:
        return synthetic.render_stroke(source, stroke)
    kind, width = stroke["kind"], stroke["width"]
    if STYLE_FAMILIES.get(style) != kind:
        raise ValueError(f"Estilo incompatible con {kind}: {style}")
    rng = np.random.default_rng(stroke["seed"])
    points = np.asarray(stroke["points"])
    length, at = synthetic.stroke_path(stroke["points"])
    margin = width + 3
    x0, y0 = np.maximum(points.min(axis=0) - margin, 0).tolist()
    x1, y1 = np.minimum(points.max(axis=0) + margin + 1, source.size).tolist()
    if length > 16000 or (x1 - x0) * (y1 - y0) > 16_000_000:
        raise ValueError("El trazo abarca demasiada superficie.")
    mask = Image.new("L", ((x1 - x0) * _SCALE, (y1 - y0) * _SCALE))
    draw = ImageDraw.Draw(mask)
    origin = np.array([x0, y0])
    if length:
        distance = np.linspace(0, length, max(13, math.ceil(length / 1.8) + 1))
        axis = np.array([at(value) for value in distance]) - origin
        tangent = np.gradient(axis, axis=0)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-8)
    else:
        angle = rng.uniform(0, math.tau)
        direction = np.array([math.cos(angle), math.sin(angle)])
        tangent = np.tile(direction, (19, 1))
        axis = np.tile(points[0] - origin, (19, 1)).astype(float)
        if kind == "scratch":
            axis += np.linspace(-0.48, 0.48, len(axis))[:, None] * width * direction
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    if kind == "scratch":
        _scratch(draw, style, axis, normal, width, rng)
    elif kind == "chip":
        _chip(draw, style, axis, normal, width, length, rng)
    else:
        _pits(draw, style, axis, normal, width, length, rng)

    mask = mask.resize((x1 - x0, y1 - y0), Image.Resampling.BOX)
    box = mask.getbbox()
    if box is None:
        # Una estría fragmentada muy corta puede quedar fuera del borde de la foto.
        x, y = points[0] - origin
        ImageDraw.Draw(mask).point((int(x), int(y)), fill=255)
        box = mask.getbbox()
    bx, by, ex, ey = box
    bx, by = max(0, bx - 2), max(0, by - 2)
    mask = mask.crop((bx, by, min(ex + 2, mask.width), min(ey + 2, mask.height)))
    x0, y0 = x0 + bx, y0 + by
    photo = source.crop((x0, y0, x0 + mask.width, y0 + mask.height)).convert("RGB")
    luminance = photo.convert("L")
    ambient = np.asarray(
        luminance.filter(ImageFilter.GaussianBlur(2)), dtype=np.float32
    )
    detail = np.asarray(luminance, dtype=np.float32) - ambient
    grain = float(np.median(np.abs(detail)))
    blur = float(np.clip(0.59 - grain * 0.055 + rng.uniform(-0.12, 0.13), 0.28, 0.72))
    shape = (
        np.asarray(mask.filter(ImageFilter.GaussianBlur(blur)), dtype=np.float32) / 255
    )
    coarse = synthetic._texture_field(mask.size, max(3, width * 0.33), rng) / 255.0
    fine = synthetic._texture_field(mask.size, max(2, width * 0.11), rng) / 255.0
    base = (
        synthetic.BRUSH_COLORS[stroke.get("color", "gray")][1]
        or synthetic.PRESETS[kind]["color"]
    )
    material = np.asarray(base, dtype=float) + rng.uniform(-10, 9)
    tarnish = rng.uniform(0, 1) if kind != "scratch" else rng.uniform(0, 0.48)
    tint = np.array([23, 1, -14]) * tarnish
    local = np.median(ambient[shape > 0])
    lighting = np.clip((ambient - local) * 0.66 + (local - 145) * 0.28, -45, 33)
    gradient_y, gradient_x = (
        np.gradient(np.pad(shape, 1, mode="edge"))[i][1:-1, 1:-1] for i in (0, 1)
    )
    relief = (0.78 * gradient_y + 0.22 * gradient_x) * (
        -33 if kind == "pitting" else 19
    )
    tone = lighting + detail * 0.71 + (coarse - 0.5) * 33 + (fine - 0.5) * 20 + relief
    tone += rng.normal(0, min(4, 1 + 0.5 * grain), shape.shape)
    rgb = material + tone[:, :, None] + coarse[:, :, None] * tint
    coverage = np.clip(0.47 + coarse * 0.46 + fine * 0.26, 0, 1)
    if style == "scuff":
        coverage *= 0.71 + 0.29 * fine
    alpha = np.rint(shape * coverage * stroke["intensity"] * 2.55).astype(np.uint8)
    rgba = np.empty((*shape.shape, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.clip(rgb, 0, 255)
    rgba[:, :, 3] = alpha
    # Priorizar centros con contraste real sobre el sustrato local.
    contrast = np.abs(np.asarray(photo, dtype=float) - rgba[:, :, :3]).max(axis=2)
    salience = alpha * (0.30 + np.minimum(1, contrast / 48.0))

    def center_at(distance):
        x, y = at(distance)
        cx, cy = x - x0, y - y0
        radius = width + 2
        lx, ly = max(0, math.floor(cx - radius)), max(0, math.floor(cy - radius))
        region = salience[
            ly : math.ceil(cy + radius) + 1, lx : math.ceil(cx + radius) + 1
        ]
        yy, xx = np.nonzero(region >= 0.70 * region.max())
        index = np.argmin((xx + lx - cx) ** 2 + (yy + ly - cy) ** 2)
        return [int(xx[index]) + lx + x0, int(yy[index]) + ly + y0]

    centers = [center_at(0.5 * length)]
    if length >= max(64, 3 * width):
        pair = [center_at(0.25 * length), center_at(0.75 * length)]
        if math.dist(*pair) >= max(24, width):
            centers = pair
    return Image.fromarray(rgba), (x0, y0), centers
