"""Desgaste local de pintura a resolución nativa. La clase sigue siendo coating_loss."""

import math

import cv2
import numpy as np

from . import joints

JOINT_LABELS = {"collar": "Desgaste junto al bulón", "seam": "Borde de unión"}
LABELS = {
    "flake": "Escama irregular",
    "edge": "Pérdida en arista",
    "rub": "Abrasión difusa",
    "score": "Raspón interrumpido",
    "cluster": "Picado agrupado",
}
# Proporciones de diseño, no frecuencias inferidas de las etiquetas puntuales.
WEIGHTS = (0.34, 0.26, 0.16, 0.12, 0.12)
RADIUS = 72


def paint(rgb, tower, white):
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    if white:
        return (
            (r >= 117)
            & (g >= 127)
            & (b >= 138)
            & (abs(g - r) < 33)
            & (b - r >= -8)
            & (b - r < 56)
            & (abs(b - g) < 29)
        )
    if tower == "T04":
        return (
            (r > 76)
            & (r - g >= 14)
            & (r - b >= 5)
            & (r - b < 58)
            & (b - g >= 0)
            & (b - g < 31)
        )
    if tower == "T02":
        return (r > 70) & (r - g > 0.51 * r) & (r - b > 0.51 * r) & (abs(b - g) < 34)
    if tower == "T05":
        return (r > 82) & (r - g >= 22) & (r - b > 12) & (g - b < 6) & (b - g < 28)
    if tower == "T01":
        return (r > 90) & (r - g >= 35) & (r - b >= 39) & (abs(b - g) < 25)
    return (r > 73) & (r - g >= 23) & (r - b >= 14) & (abs(b - g) < 35)


def candidates(photo, mask, row, white):
    """Propone a baja resolución. El control final usa cada píxel original."""
    step = 4
    rgb = photo[::step, ::step]
    valid = paint(rgb, row["tower_id"], white) & (mask[::step, ::step] != 0)
    valid = cv2.erode(valid.astype("uint8"), np.ones((3, 3), "uint8"))
    near = np.zeros_like(valid)
    # El contorno de la torre puede incluir objetos de color similar al fondo.
    # Un perfil debe continuar al menos 100 px en una dirección de la foto.
    _, components, stats, _ = cv2.connectedComponentsWithStats(valid)
    long_enough = stats[:, 2:4].max(axis=1) * step >= 100
    long_enough[0] = False
    valid = long_enough[components].astype("uint8")
    accepted = set()
    for x, y in row["objects"]["center"]:
        cx, cy = round(x / step), round(y / step)
        if white:
            # Exigir que una mayoría de la vecindad de un centro sea clara
            # y que el candidato pertenezca a esa misma pieza de pintura.
            patch = components[max(0, cy - 4) : cy + 5, max(0, cx - 4) : cx + 5]
            ids, counts = np.unique(patch[patch > 0], return_counts=True)
            if not len(ids) or counts.max() < 0.55 * patch.size:
                continue
            accepted.add(ids[counts.argmax()])
        cv2.circle(near, (cx, cy), 13 if white else 42, 1, -1)
    if white:
        valid &= near & np.isin(components, list(accepted))
    elif (near & valid).sum() > 100:
        valid &= near
    yy, xx = np.nonzero(valid)
    h, w = photo.shape[:2]
    points = np.column_stack((xx, yy)) * step
    return points[
        ((points >= RADIUS) & (points < (w - RADIUS, h - RADIUS))).all(axis=1)
    ]


def _field(shape, scale, rng):
    h, w = shape
    noise = rng.normal(
        size=(max(2, round(h / scale)), max(2, round(w / scale)))
    ).astype("f")
    return cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)


def _frame(gray, support, edge, rng):
    """Tangente de un borde próximo o dirección dominante del perfil."""
    smoothed = cv2.GaussianBlur(gray, (0, 0), 1.25)
    gy, gx = np.gradient(smoothed)
    mag = np.hypot(gx, gy)
    y, x = np.mgrid[-RADIUS:RADIUS, -RADIUS:RADIUS]
    dist = np.hypot(x, y)
    # Los gradientes externos sirven para orientar, nunca para colorear el fondo.
    score = mag * (dist < 16) / (1 + dist * 0.12)
    if edge:
        iy, ix = np.unravel_index(score.argmax(), score.shape)
        if mag[iy, ix] < 4:
            return None
        angle = math.atan2(gy[iy, ix], gx[iy, ix])
        dx, dy = math.cos(angle), math.sin(angle)
        # Una textura rugosa también produce máximos. Exigir una arista
        # sostenida a ambos lados del máximo, con la misma polaridad.
        t = np.arange(-9, 10)
        sy, sx = np.rint(iy + t * dx).astype(int), np.rint(ix - t * dy).astype(int)
        if (
            np.count_nonzero(gx[sy, sx] * dx + gy[sy, sx] * dy > 0.42 * mag[iy, ix])
            < 13
        ):
            return None
        # El lado pintado debe continuar a lo largo de la arista.
        inward = 1 if ((ix - RADIUS) * dx + (iy - RADIUS) * dy) < 0 else -1
        offset = 2.8 * inward
        cx, cy = ix - RADIUS + dx * offset, iy - RADIUS + dy * offset
        if not support[round(cy) + RADIUS, round(cx) + RADIUS]:
            return None
    else:
        cx, cy = 0, 0
        weight = np.exp(-((dist / 26) ** 2))
        a = ((gx**2 - gy**2) * weight).sum()
        b = (2 * gx * gy * weight).sum()
        angle = 0.5 * math.atan2(b, a) + rng.normal(0, 0.14)
        if rng.random() < 0.23:
            angle += rng.uniform(-1.4, 1.4)
        dx, dy = math.cos(angle), math.sin(angle)
    return (x - cx) * dy - (y - cy) * dx, (x - cx) * dx + (y - cy) * dy


def _shape(style, u, v, scale, rng, aspect=None):
    """Contorno de nivel rugoso con islotes de pintura intacta y pérdida parcial."""
    coarse = _field(u.shape, max(2, scale * 0.42), rng)
    fine = _field(u.shape, 1.8, rng)
    length = scale * rng.uniform(0.68, 1.35)
    width = scale * rng.uniform(0.33, 0.69)
    if aspect is not None:
        width = np.clip(length / aspect, 1.8, scale * 0.85)
    if style == "cluster":
        field = np.full_like(u, -10.0)
        for i in range(rng.integers(4, 10)):
            x, y = (
                (rng.normal(0, 0.52) * length, rng.normal(0, 0.55) * width)
                if i
                else (0, 0)
            )
            radius = rng.uniform(0.11, 0.32) * scale
            field = np.maximum(field, 1 - np.hypot(u - x, 1.24 * (v - y)) / radius)
    else:
        if style in ("edge", "score"):
            length = min(47, length * rng.uniform(2.2, 3.9))
            width = min(4.1, scale * rng.uniform(0.15, 0.33))
            if style == "score":
                width *= 0.62
                v = v + 0.12 * scale * np.sin(3 * u / length + rng.uniform(0, 6))
        elif style == "rub":
            length *= 1.65
        field = 1 - np.hypot(u / length, v / width)
    depth = field + 0.26 * coarse + 0.17 * fine
    if style == "rub":
        return np.clip(depth + 0.31, 0, 1) ** 1.45
    return np.clip(0.48 + 3.5 * depth, 0, 1)


def _layered_material(rgb, gray, shape, target, light, opacity, sigma, rng, dark=False):
    """Pintura residual, imprimación y metal, con transiciones a escala de la foto."""
    # Las partes más internas pierden imprimación primero. El campo irregular
    # deja pequeños restos de color incluso en una escama grande.
    inside = cv2.distanceTransform((shape > 0.45).astype("uint8"), cv2.DIST_L2, 5)
    width = max(float(inside.max()), 1.0)
    field = _field(gray.shape, max(2.5, width * 0.65), rng)
    grain = _field(gray.shape, 1.35, rng)
    depth = np.clip(-0.14 + 1.6 * inside / width + 0.48 * field + 0.21 * grain, 0, 1)
    # La cara iluminada lleva la misma sombra y el mismo ruido que su entorno.
    base = cv2.GaussianBlur(gray, (0, 0), sigma + 0.7)
    ambient = (base - light) * 0.82
    substrate = target + (ambient + field * 15 + grain * 9)[..., None]
    primer = light + ambient + np.clip((target.mean() - light) * 0.62 + 38, 14, 74)
    primer = primer[..., None] + np.array([4, 1, -3])
    if dark:
        # Imprimación grafito, más oscura que el soporte incluso a contraluz.
        primer = np.minimum(base * 0.68, 83)[..., None] + np.array([3, 0, -3])
        substrate = np.clip(substrate, 5, 78)
    material = primer + (substrate - primer) * depth[..., None]
    # Usar el relieve en el borde, sin una línea de grosor fijo alrededor.
    edge = cv2.GaussianBlur(shape, (0, 0), 0.68)
    gy, gx = np.gradient(edge)
    bevel = (gy + 0.35 * gx) * rng.uniform(23, 45)
    # Grupos de pintura que aún se adhieren al interior de las escamas grandes.
    islands = np.clip((-field - grain * 0.45 - 0.72) * 1.4, 0, 1) * np.clip(
        (width - 2) / 3, 0, 1
    )
    coverage = (
        shape
        * (1 - 0.74 * islands)
        * np.clip(opacity + 0.14 * field + 0.11 * (depth - 0.5), 0.25, 1)
    )
    pigment = rgb.astype(float) - (gray - base)[..., None]
    loss = (material + bevel[..., None] - pigment) * coverage[..., None]
    # Desenfocar el cambio premultiplicado evita contaminar los bordes de metal
    # con un tono plano o volver a desenfocar la imagen original.
    return cv2.GaussianBlur(loss, (0, 0), sigma)


def _appearance(rgb, gray, shape, tower, white, style, rng, version, dark=False):
    # Comparar la pendiente de las mismas aristas a dos escalas.
    # Así el ruido fino del sensor no hace parecer enfocada una toma borrosa.
    def slope(scale):
        return np.hypot(*np.gradient(cv2.GaussianBlur(gray, (0, 0), scale)))

    sharp, soft = slope(1.0), slope(3.0)
    strong = soft > max(2.0, 0.6 * soft.max())
    ratio = (sharp[strong].max() / soft.max()) if strong.any() else 1.95
    sigma = float(np.clip(4.12 - 1.38 * ratio, 0.81, 2.85))
    if style == "rub":
        sigma *= 1.23
    local = np.median(rgb[shape > 0.5], axis=0)
    light = local @ [0.299, 0.587, 0.114]
    if dark:
        tint = rng.choice([[0, 0, 0], [-7, 0, 6], [11, 0, -8], [5, -2, -4]])
        target = min(65, light * rng.uniform(0.26, 0.54)) + tint
        opacity = rng.uniform(0.82, 1.0)
        change = _layered_material(
            rgb, gray, shape, target, light, opacity, sigma, rng, dark=True
        )
        return np.clip(np.rint(rgb + change), 0, rgb).astype("uint8"), sigma
    if white:
        delta = -rng.uniform(40, 105)
    elif tower == "T01":
        delta = rng.uniform(39, 91)
    elif rng.random() < (0.28 if tower == "T04" else 0.48):
        delta = -rng.uniform(15, 53)
    else:
        delta = rng.uniform(4, 33)
    # Imprimación gris fría bajo la pintura. Conservar gradientes, grano y sombras.
    tint = np.array([-6, -1, 5]) * rng.uniform(0.3, 1.6)
    target = np.clip(light + delta, 33, 232) + tint
    opacity = rng.uniform(0.65, 0.97)
    if tower in ("T04", "T05") and not white:
        opacity *= 0.78
    if style == "rub":
        opacity *= 0.74
    if version == 4:
        change = _layered_material(rgb, gray, shape, target, light, opacity, sigma, rng)
    else:
        detail = gray - cv2.GaussianBlur(gray, (0, 0), 1.2)
        alpha = cv2.GaussianBlur(shape, (0, 0), sigma)
        tone = 0.79 * (gray - light) + 0.18 * detail
        tone += _field(gray.shape, 4, rng) * rng.uniform(3, 9)
        tone += np.gradient(alpha, axis=0) * rng.uniform(9, 33)
        # Variación del espesor residual y del tono del metal, suavizada con la foto.
        patina = cv2.GaussianBlur(_field(gray.shape, 3.5, rng), (0, 0), sigma)
        depth = np.clip(opacity + 0.14 * patina, 0.25, 1.0)
        change = (target + tone[..., None] - rgb) * (alpha * depth)[..., None]
    # El JPEG de origen suele tener menos resolución cromática que de luminancia.
    luma = change @ [0.299, 0.587, 0.114]
    chroma = cv2.GaussianBlur(change - luma[..., None], (0, 0), 0.85)
    out = np.clip(np.rint(rgb + luma[..., None] + chroma), 0, 255).astype("uint8")
    return out, sigma


def proposal(
    rgb,
    valid,
    tower,
    white,
    style,
    seed,
    compact=False,
    *,
    version=4,
    bolt=None,
    dark=False,
    profile=None,
):
    rng = np.random.default_rng(seed)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f")
    surface = paint(rgb, tower, white)
    if bolt is not None:
        # Confirmar la neutralidad del metal a resolución nativa. Entre
        # montantes pueden quedar huecos con tonos cálidos del suelo.
        y, x = np.mgrid[-RADIUS:RADIUS, -RADIUS:RADIUS]
        core = rgb[np.hypot(x, y) < 0.8 * bolt.radius]
        _, green, blue = core.mean(axis=0)
        if green - blue > 6 or np.mean(np.ptp(core, axis=1)) > 34:
            return None
        joint = joints.joint_frame(gray, surface, bolt.radius, style, rng)
        if joint is None:
            return None
        u, v, surface = joint
        frame = u, v
        half_length = np.clip(bolt.radius * rng.uniform(0.88, 1.55), 6, 21)
        if style == "seam":
            half_length *= 1.3
        thickness = np.clip(bolt.radius * 0.22, 1.8, 4.1)
        depth = 1 - np.hypot(u / half_length, v / thickness)
        depth += 0.35 * _field(gray.shape, 3.6, rng) + 0.22 * _field(
            gray.shape, 1.6, rng
        )
        shape = np.clip(0.45 + depth * 3.2, 0, 1)
        if shape[~surface].sum() > shape.sum() * 0.44:
            return None
        shape[~surface] = 0
    else:
        frame = _frame(gray, surface, style == "edge", rng)
        if frame is None:
            return None
        room = cv2.distanceTransform(surface.astype("uint8"), cv2.DIST_L2, 3)[
            RADIUS, RADIUS
        ]
        scale = rng.uniform(4.2, 6 if compact else np.clip(room * 0.82, 6, 16))
        aspect = None
        if profile and not compact:
            paint_name = "white" if white else "red"
            level = "high" if gray[RADIUS, RADIUS] >= 145 else "low"
            info = profile.get(
                f"{tower}_{paint_name}_{level}", profile[f"{tower}_{paint_name}_high"]
            )
            quantiles = [10, 25, 50, 75, 90]
            length = np.interp(rng.uniform(10, 90), quantiles, info["length"])
            aspect = np.interp(rng.uniform(10, 90), quantiles, info["aspect"])
            scale = np.clip(length * 0.61, 3.7, max(5, min(16, room)))
        shape = _shape(style, *frame, scale, rng, aspect)
    if not (shape > 0.5).any():
        return None
    # Rechazar el cruce de una silueta en vez de recortar una mancha por su borde.
    if (
        np.any((shape > 0.42) & ~surface)
        or np.any(shape[[0, -1], :])
        or np.any(shape[:, [0, -1]])
    ):
        return None
    out, sigma = _appearance(rgb, gray, shape, tower, white, style, rng, version, dark)
    out[~surface] = rgb[~surface]
    contrast = np.abs(out.astype(np.int16) - rgb).max(axis=2)
    footprint = contrast > 0
    if dark:
        contrast = gray - cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)
    if np.any(footprint & ~valid) or (contrast >= 10).sum() < 13:
        return None
    # Descartar ruido puntual y no etiquetar el espacio entre islas.
    visible = cv2.GaussianBlur(contrast.astype("f"), (5, 5), 1)
    if visible.max() < 13:
        return None
    u, v = frame
    sites = [0]
    extent = u[contrast >= 10]
    if np.ptp(extent) >= 62:
        sites = np.percentile(extent, [22, 78])
    centers = []
    for site in sites:
        score = visible / (1 + ((u - site) ** 2 + v**2) / 64)
        score[contrast < (18 if dark else 12)] = 0
        if not score.any():
            return None
        y, x = np.unravel_index(score.argmax(), score.shape)
        centers.append([int(x), int(y)])
    if len(centers) == 2 and math.dist(*centers) < 21:
        centers = centers[:1]
    return out, centers, round(sigma, 2)


def _fasteners(photo, mask, tower):
    small = photo[::2, ::2]
    support = paint(small, tower, False) & (mask[::2, ::2] > 0)
    return joints.fasteners(small, support)


def _joint_proposal(photo, bolts, valid, tower, rng, dark=False):
    if not bolts:
        return None
    order = rng.permutation(len(bolts))[:12]
    for style in ("seam", "collar") if rng.random() < 0.52 else ("collar", "seam"):
        for index in order:
            bolt = bolts[index]
            x, y = bolt.x, bolt.y
            roi = np.s_[y - RADIUS : y + RADIUS, x - RADIUS : x + RADIUS]
            for _ in range(3 if style == "collar" else 1):
                seed = int(rng.integers(2**32))
                patch = proposal(
                    photo[roi],
                    valid[roi].astype(bool),
                    tower,
                    False,
                    style,
                    seed,
                    bolt=bolt,
                    dark=dark,
                )
                if patch is not None:
                    return patch, style, seed, bolt
    return None


def prepare_surface(photo, mask, row):
    """Reutilizar las mismas ubicaciones candidatas en las rondas de una foto."""
    pools = [candidates(photo, mask, row, white) for white in (False, True)]
    return pools, _fasteners(photo, mask, row["tower_id"])


def generate(
    photo,
    mask,
    row,
    rng,
    *,
    version=4,
    surface=None,
    target_count=None,
    dark=False,
    layers=None,
    profile=None,
):
    """Devuelve la variante RGB y sus marcas con centros en coordenadas originales."""
    if version not in (3, 4):
        raise ValueError("Versión de desgaste desconocida")
    original = row["objects"]
    valid = mask.astype("uint8").copy()
    for x, y in original["center"] + original.get("ignore", []):
        cv2.circle(valid, (round(x), round(y)), 20, 0, -1)
    for x, y, x1, y1 in row.get("ignore_regions_xyxy", []):
        cv2.rectangle(valid, (int(x), int(y)), (math.ceil(x1), math.ceil(y1)), 0, -1)
    pools, bolts = surface if surface is not None else prepare_surface(photo, mask, row)
    if target_count is None:
        count = min(
            8,
            max(
                1,
                round(math.sqrt(1 + len(original["center"])) * rng.uniform(0.7, 1.35)),
            ),
        )
        joint_slots = {count - 1} if count >= 2 else set()
    else:
        if not 1 <= target_count <= 20:
            raise ValueError("Se requieren entre 1 y 20 marcas.")
        count = target_count
        joint_slots = (
            set(rng.choice(count, size=1 + int(count >= 10), replace=False))
            if count >= 2
            else set()
        )
        white_probability = rng.uniform(0.12, 0.48)
        spacing = int(rng.integers(28, 49) if dark else rng.integers(38, 64))
        if profile:
            spacing = int(rng.integers(20, 36))
        styles = []
    result = photo.copy()
    marks = []
    for i in range(count):
        # Las uniones forman parte del total de marcas.
        joint = None
        if version == 4 and i in joint_slots:
            joint = _joint_proposal(photo, bolts, valid, row["tower_id"], rng, dark)
        if joint:
            patch, style, seed, bolt = joint
            x, y = bolt.x, bolt.y
            white = False
            roi = np.s_[y - RADIUS : y + RADIUS, x - RADIUS : x + RADIUS]
        else:
            patch = None
            if target_count is None or profile:
                style = str(rng.choice(list(LABELS), p=WEIGHTS))
                prefer_white = rng.random() < (0.28 if profile else 0.21)
            else:
                # Barajar sin repetir dentro de cada grupo de cinco formas.
                if not styles:
                    styles = list(
                        rng.choice(
                            list(LABELS), size=len(LABELS), p=WEIGHTS, replace=False
                        )
                    )
                style = str(styles.pop(0))
                prefer_white = rng.random() < white_probability
            # Agrupar parte de los daños sobre un mismo perfil sin cruzar la máscara.
            nearby = None
            if profile and marks and rng.random() < 0.55 and len(pools[prefer_white]):
                center = marks[int(rng.integers(len(marks)))]["centers"][0]
                candidates_local = pools[prefer_white]
                nearby = candidates_local[
                    (np.abs(candidates_local - center) <= 56).all(axis=1)
                ]
            for attempt in range(100):
                white = prefer_white if attempt < 22 else False
                if attempt == 30:
                    style = "flake"
                if not len(pools[white]):
                    white = not white
                if not len(pools[white]):
                    break
                pool = (
                    nearby
                    if attempt < 14 and nearby is not None and len(nearby)
                    else pools[white]
                )
                x, y = map(int, pool[rng.integers(len(pool))])
                if not valid[y, x]:
                    continue
                roi = np.s_[y - RADIUS : y + RADIUS, x - RADIUS : x + RADIUS]
                seed = int(rng.integers(2**32))
                patch = proposal(
                    photo[roi],
                    valid[roi].astype(bool),
                    row["tower_id"],
                    white,
                    style,
                    seed,
                    attempt >= 30,
                    version=version,
                    dark=dark,
                    profile=profile,
                )
                if patch is None:
                    continue
                break
        if patch is None:
            continue
        pixels, centers, sigma = patch
        changed = np.any(pixels != photo[roi], axis=2)
        if layers is not None:
            layers.append((roi, pixels, changed))
        result[roi][changed] = pixels[changed]
        valid[roi][changed] = 0
        for center in centers:
            center[0] += x - RADIUS
            center[1] += y - RADIUS
            cv2.circle(
                valid, tuple(center), 48 if target_count is None else spacing, 0, -1
            )
        marks.append(
            {
                "style": style,
                "surface": "white" if white else "red",
                "seed": seed,
                "anchor": [x, y],
                "sigma": sigma,
                "centers": centers,
            }
        )
        if joint:
            marks[-1]["bolt_radius"] = bolt.radius
    if not marks:
        raise ValueError(f"Sin superficie válida en {row['file_name']}")
    return result, marks
