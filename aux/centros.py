"""Figuras y evaluación de puntos, sin entrenar ni escribir sobre los datos.

Los centros derivados de cajas son referencias provisionales, no nuevos labels.
Las funciones devuelven figuras/tablas; no descargan archivos ni guardan resultados.
"""

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image
from scipy.optimize import linear_sum_assignment

COLORS = {"blue": "#2563eb", "orange": "#ea580c", "green": "#059669", "ink": "#172b4d"}


def configure_style():
    """Estilo local al proceso de visualización."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#f8fafc",
            "axes.facecolor": "#f8fafc",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelcolor": COLORS["ink"],
            "text.color": COLORS["ink"],
            "figure.dpi": 110,
            "savefig.dpi": 130,
        }
    )


def load_context(root):
    """Carga la instantánea local, sin imports de frameworks ni descargas."""
    root = Path(root).resolve()
    path = root / "data/annotations/detection/metadata.jsonl"
    records = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    return {
        "root": root,
        "records": records,
        "metadata_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def centers(boxes):
    """XYWH → centros de caja XY; mantiene forma (0, 2) si no hay objetos."""
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return b[:, :2] + b[:, 2:] / 2


def inventory(context):
    rows = []
    for tower in sorted({r["tower_id"] for r in context["records"]}):
        records = [r for r in context["records"] if r["tower_id"] == tower]
        boxes = [b for r in records for b in r["objects"]["bbox"]]
        rows.append(
            {
                "torre": tower,
                "imágenes": len(records),
                "cajas": len(boxes),
                "vacías": sum(not r["objects"]["bbox"] for r in records),
                "lado_corto_mediano_px": float(np.median([min(b[2:]) for b in boxes]))
                if boxes
                else np.nan,
                "imágenes_locales": sum(
                    (context["root"] / "data/raw" / r["file_name"]).is_file()
                    for r in records
                ),
            }
        )
    return pd.DataFrame(rows).set_index("torre")


def inventory_figure(context):
    data = inventory(context)
    colors = [
        COLORS["blue"]
        if t in {"T01", "T03", "T04"}
        else COLORS["orange"]
        if t == "T05"
        else COLORS["green"]
        if t == "T02"
        else "#94a3b8"
        for t in data.index
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    for ax, column, title in zip(
        axes,
        ["imágenes", "lado_corto_mediano_px"],
        ["Volumen del inventario", "Escala de las cajas fuente"],
    ):
        bars = ax.bar(data.index, data[column], color=colors)
        ax.bar_label(bars, fmt="%.0f", padding=3)
        ax.set(
            title=title,
            ylabel="Imágenes" if column == "imágenes" else "Píxeles originales",
        )
        ax.set_ylim(0, data[column].max() * 1.22)
    fig.suptitle(
        "Azul: train · naranja: val · verde: test · gris: excluida", fontsize=11
    )
    return fig


def _image(context, record):
    with Image.open(context["root"] / "data/raw" / record["file_name"]) as image:
        return image.convert("RGB")


def _record(context, text):
    return next(r for r in context["records"] if text in r["file_name"])


def _crop(context, record, size=1024, target=None):
    boxes = record["objects"]["bbox"]
    target = (
        target if target is not None else int(np.argmax([b[2] * b[3] for b in boxes]))
    )
    x, y = centers([boxes[target]])[0]
    left = max(0, min(record["width"] - size, int(x - size / 2)))
    top = max(0, min(record["height"] - size, int(y - size / 2)))
    return _image(context, record).crop((left, top, left + size, top + size)), left, top


def _draw_boxes(ax, boxes, left, top):
    for x, y, w, h in boxes:
        ax.add_patch(
            Rectangle(
                (x - left, y - top), w, h, fill=False, edgecolor="#22d3ee", lw=1.4
            )
        )


def gallery(context):
    """Mismos píxeles: cajas y sus centros; no propone puntos manuales nuevos."""
    names = [
        "DJI_20261001113254_0726_D",
        "DJI_20260803131437_0003_D",
        "video_frame__DJI_20260918113625_0619_D__t16.79s",
    ]
    fig, axes = plt.subplots(3, 2, figsize=(11, 13), layout="constrained")
    for row, name in enumerate(names):
        r = _record(context, name)
        image, left, top = _crop(context, r)
        points = centers(r["objects"]["bbox"]) - [left, top]
        for ax in axes[row]:
            ax.imshow(image)
            ax.set(xlim=(0, 1024), ylim=(1024, 0))
            ax.axis("off")
        _draw_boxes(axes[row, 0], r["objects"]["bbox"], left, top)
        axes[row, 1].scatter(*points.T, c="#fbbf24", marker="+", s=100, linewidths=2)
        axes[row, 0].set_title(f"{r['tower_id']} · cajas existentes")
        axes[row, 1].set_title("Centros de caja provisionales")
        axes[row, 0].text(
            0.01,
            0.01,
            f"Recorte 1024 px · origen ({left}, {top})",
            transform=axes[row, 0].transAxes,
            fontsize=8,
            color="white",
            bbox={"facecolor": "#172b4d", "alpha": 0.85, "edgecolor": "none"},
        )
    fig.suptitle(
        "Cambiar la representación no verifica la semántica del label", fontsize=15
    )
    return fig


def ambiguity_figure(context):
    """Un caso documentado ambiguo y un centro fuera de la máscara de estructura."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    r = _record(context, "camera_crop__DJI_20260706135949_0406_D")
    image, left, top = _crop(context, r, size=220, target=1)
    axes[0].imshow(image)
    _draw_boxes(axes[0], [r["objects"]["bbox"][1]], left, top)
    axes[0].set_title("T03 · punto ambiguo ya anotado\nZoom de 220 px originales")
    found = None
    for r in context["records"]:
        if r["tower_id"] not in {"T02", "T04", "T05"}:
            continue
        p = (
            context["root"]
            / "data/annotations/segmentation/masks"
            / r["tower_id"]
            / (Path(r["file_name"]).name + ".png")
        )
        if not p.is_file():
            continue
        with Image.open(p) as mask:
            mask = np.asarray(
                mask.convert("L").resize(
                    (r["width"], r["height"]), Image.Resampling.NEAREST
                )
            )
        for i, (x, y, w, h) in enumerate(r["objects"]["bbox"]):
            cx, cy = centers([[x, y, w, h]])[0]
            if (
                w * h > 0
                and 512 <= cx <= r["width"] - 512
                and 512 <= cy <= r["height"] - 512
                and mask[
                    min(int(cy), mask.shape[0] - 1), min(int(cx), mask.shape[1] - 1)
                ]
                == 0
            ):
                found = r, i, mask
                break
        if found:
            break
    if found:
        r, i, mask = found
        image, left, top = _crop(context, r, target=i)
        axes[1].imshow(image)
        overlay = np.zeros((1024, 1024, 4))
        local = mask[top : top + 1024, left : left + 1024] > 0
        overlay[: local.shape[0], : local.shape[1]][local] = [0, 0.8, 0.5, 0.25]
        axes[1].imshow(overlay)
        _draw_boxes(axes[1], [r["objects"]["bbox"][i]], left, top)
        pt = centers([r["objects"]["bbox"][i]])[0] - [left, top]
        axes[1].scatter(*pt, marker="X", s=130, c="#f97316", edgecolors="white")
        axes[1].set_title(
            f"{r['tower_id']} · centro fuera de la máscara\nVerde: estructura anotada; cruz: centro de caja"
        )
    else:
        axes[1].text(0.5, 0.5, "No se encontró un caso local compatible", ha="center")
    for ax in axes:
        ax.axis("off")
    return fig


def point_targets(points, shape, stride=4, sigma=2.0):
    """Target tipo CenterNet: picos enteros en la grilla y offsets fraccionales.

    sigma está en celdas de salida. Las colisiones se devuelven explícitamente;
    no hay forma de representar dos offsets distintos en la misma celda.
    """
    if stride <= 0 or sigma <= 0:
        raise ValueError("stride y sigma deben ser positivos")
    height, width = shape
    h, w = int(np.ceil(height / stride)), int(np.ceil(width / stride))
    yy, xx = np.mgrid[:h, :w]
    heat = np.zeros((h, w), dtype=float)
    targets, occupied, collisions = [], set(), 0
    for x, y in np.asarray(points, dtype=float).reshape(-1, 2):
        if not (0 <= x < width and 0 <= y < height):
            continue
        scaled = np.array([x, y]) / stride
        cell = np.floor(scaled).astype(int)
        key = tuple(cell)
        collisions += int(key in occupied)
        occupied.add(key)
        heat = np.maximum(
            heat, np.exp(-((xx - cell[0]) ** 2 + (yy - cell[1]) ** 2) / (2 * sigma**2))
        )
        targets.append({"cell": key, "offset": scaled - cell})
    return heat, targets, collisions


def heatmap_figure(context):
    r = _record(context, "DJI_20261001113254_0726_D")
    image, left, top = _crop(context, r)
    points = centers(r["objects"]["bbox"]) - [left, top]
    points = points[np.all((points >= 0) & (points < 1024), axis=1)]
    heat, targets, collisions = point_targets(points, (1024, 1024))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7), layout="constrained")
    axes[0].imshow(image)
    axes[0].scatter(*points.T, c="#fbbf24", marker="+", s=90)
    axes[0].set_title("Referencia provisional · centros de caja")
    m = axes[1].imshow(heat, cmap="magma", vmin=0, vmax=1, extent=(0, 1024, 1024, 0))
    axes[1].set_title(
        f"Target gaussiano · salida 256²\nstride 4 · {collisions} colisiones"
    )
    fig.colorbar(m, ax=axes[1], fraction=0.04, label="Intensidad del target")
    t = targets[0]
    cell = np.array(t["cell"])
    off = t["offset"]
    axes[2].scatter(*cell, s=80, c=COLORS["blue"], label="Celda entera")
    axes[2].scatter(*(cell + off), s=80, c=COLORS["orange"], label="Punto refinado")
    axes[2].annotate(
        "", cell + off, cell, arrowprops={"arrowstyle": "->", "color": COLORS["ink"]}
    )
    axes[2].set(
        xlim=(cell[0] - 0.6, cell[0] + 1.3),
        ylim=(cell[1] + 1.3, cell[1] - 0.6),
        title="Offset: recupera la fracción de celda",
        xlabel="x / stride",
        ylabel="y / stride",
    )
    axes[2].grid(alpha=0.2)
    axes[2].legend(loc="lower left")
    for ax in axes[:2]:
        ax.axis("off")
    return fig


def match_points(predictions, truth, radius):
    """Máxima cardinalidad dentro del radio y luego mínima distancia total.

    Los dummies permiten no emparejar. La penalización domina la suma de todas
    las distancias admisibles: evita asignar lejos y filtrar después.
    """
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Radio positivo y finito")
    p = np.asarray(predictions, dtype=float).reshape(-1, 2)
    g = np.asarray(truth, dtype=float).reshape(-1, 2)
    if not np.isfinite(p).all() or not np.isfinite(g).all():
        raise ValueError("Los puntos deben ser finitos")
    pairs = []
    if len(p) and len(g):
        distance = np.linalg.norm(p[:, None] - g[None], axis=2)
        penalty = (min(len(p), len(g)) + 1) * (radius + 1)
        cost = np.full((len(p), len(g) + len(p)), penalty)
        cost[:, : len(g)] = np.where(distance <= radius, distance, 2 * penalty)
        rows, cols = linear_sum_assignment(cost)
        pairs = [
            (int(i), int(j), float(distance[i, j]))
            for i, j in zip(rows, cols)
            if j < len(g) and distance[i, j] <= radius
        ]
    return {
        "pairs": pairs,
        "tp": len(pairs),
        "fp": len(p) - len(pairs),
        "fn": len(g) - len(pairs),
    }


def matching_figure(context):
    r = _record(context, "DJI_20261001113254_0726_D")
    image, left, top = _crop(context, r)
    truth = centers(r["objects"]["bbox"]) - [left, top]
    truth = truth[np.all((truth > 40) & (truth < 984), axis=1)][:5]
    predicted = np.vstack([truth[:-1] + [8, -5], truth[0] + [-9, 3], [800, 850]])
    result = match_points(predicted, truth, radius=22)
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    ax.imshow(image)
    for g in truth:
        ax.add_patch(Circle(g, 22, color=COLORS["green"], fill=False, lw=2))
    ax.scatter(*truth.T, marker="+", s=110, c="#4ade80", label="Referencia provisional")
    matched = {i for i, _, _ in result["pairs"]}
    for i, p in enumerate(predicted):
        ax.scatter(
            *p,
            c="#38bdf8" if i in matched else "#f97316",
            marker="o" if i in matched else "x",
            s=90,
        )
    for i, j, _ in result["pairs"]:
        ax.plot(*np.vstack([predicted[i], truth[j]]).T, color="white", lw=1)
    ax.set(
        xlim=(0, 1024),
        ylim=(1024, 0),
        title=f"Ejemplo simulado sobre foto real · TP={result['tp']} / FP={result['fp']} / FN={result['fn']}",
    )
    ax.legend(loc="lower left")
    ax.axis("off")
    return fig


def saved_predictions(context, radii=(5, 10, 20, 40)):
    """Evalúa JSON existentes de T02; no ejecuta modelos ni ajusta umbrales.

    Exige todas las imágenes declaradas para evitar reportes parciales silenciosos.
    Si no está la carpeta, devuelve una tabla vacía identificada por attrs.
    """
    directory = context["root"] / "artifacts/predictions/test_rfdetr_medium_real"
    if not directory.is_dir():
        result = pd.DataFrame()
        result.attrs["status"] = "Predicciones opcionales no disponibles"
        return result
    totals = {r: {"TP": 0, "FP": 0, "FN": 0, "distances": []} for r in radii}
    records = [r for r in context["records"] if r["tower_id"] == "T02"]
    for record in records:
        path = directory / (Path(record["file_name"]).name + ".json")
        if not path.is_file():
            raise FileNotFoundError(f"Evaluación incompleta: {path}")
        rows = json.loads(path.read_text())
        p = np.asarray(
            [
                [(d["bbox"][0] + d["bbox"][2]) / 2, (d["bbox"][1] + d["bbox"][3]) / 2]
                for d in rows
                if d["class_id"] == 0 and d["confidence"] >= 0.1
            ]
        ).reshape(-1, 2)
        g = centers(record["objects"]["bbox"])
        for radius, total in totals.items():
            m = match_points(p, g, radius)
            for key in ["TP", "FP", "FN"]:
                total[key] += m[key.lower()]
            total["distances"].extend(d for _, _, d in m["pairs"])
    output = []
    for radius, total in totals.items():
        tp, fp, fn = (total[k] for k in ["TP", "FP", "FN"])
        output.append(
            {
                "radio_px": radius,
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "precision": tp / (tp + fp) if tp + fp else 0.0,
                "recall": tp / (tp + fn) if tp + fn else 0.0,
                "F1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
                "mediana_distancia_px": float(np.median(total["distances"]))
                if total["distances"]
                else np.nan,
            }
        )
    result = pd.DataFrame(output).set_index("radio_px")
    result.attrs.update(
        images=len(records), confidence=0.1, metadata_sha256=context["metadata_sha256"]
    )
    return result


def evaluation_figure(table):
    fig, ax = plt.subplots(figsize=(9, 3.7), layout="constrained")
    if table.empty:
        ax.text(0.5, 0.5, table.attrs.get("status", "Sin predicciones"), ha="center")
        ax.axis("off")
    else:
        for column, color in [
            ("precision", COLORS["blue"]),
            ("recall", COLORS["orange"]),
        ]:
            ax.plot(table.index, 100 * table[column], "o-", color=color, label=column)
        ax.set(
            xlabel="Radio en píxeles originales (exploratorio)",
            ylabel="Porcentaje",
            title="RF-DETR existente · centros derivados, sin reentrenar",
        )
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.15)
        ax.legend()
    return fig


def pipeline_figure():
    fig, ax = plt.subplots(figsize=(13, 5.5), layout="constrained")
    boxes = {
        "foto": (0, 1, "Fotos originales\nidentidad + resolución"),
        "sfm": (2.8, 2, "COLMAP\nposes + intrínsecos"),
        "geo": (5.6, 2, "Geometría\nprofundidad / superficie"),
        "crop": (2.8, 0, "Estructura + recortes\ntransformación reversible"),
        "point": (5.6, 0, "Puntos de daño\nfoto original + confianza"),
        "assoc": (8.4, 1, "Asociación 2D–3D\nsuperficie visible"),
        "result": (11.2, 1, "Fusión entre vistas\ndefecto + evidencia"),
    }
    for key, (x, y, label) in boxes.items():
        color = (
            "#dbeafe"
            if key in {"foto", "sfm", "geo"}
            else "#d1fae5"
            if key in {"crop", "point"}
            else "#ffedd5"
        )
        ax.add_patch(
            FancyBboxPatch(
                (x - 1.15, y - 0.38),
                2.3,
                0.76,
                boxstyle="round,pad=.05",
                facecolor=color,
                edgecolor="#94a3b8",
            )
        )
        ax.text(x, y, label, ha="center", va="center", fontsize=10)
    for s, t in [
        ("foto", "sfm"),
        ("sfm", "geo"),
        ("foto", "crop"),
        ("crop", "point"),
        ("geo", "assoc"),
        ("point", "assoc"),
        ("assoc", "result"),
    ]:
        x, y, _ = boxes[s]
        u, v, _ = boxes[t]
        ax.add_patch(
            FancyArrowPatch(
                (x + 1.2, y),
                (u - 1.2, v),
                arrowstyle="->",
                mutation_scale=13,
                color="#64748b",
            )
        )
    ax.set(
        xlim=(-1.4, 12.6),
        ylim=(-0.7, 2.7),
        title="Objetivo: localizar evidencia de coating_loss sobre la torre",
    )
    ax.axis("off")
    return fig


def architecture_figure():
    """Especificación visual ResNet18–FPN; no instancia ni ejecuta una red.

    Las dimensiones se derivan para entrada 1024² y batch omitido. M2–M5
    son las sumas laterales; solo M2 se refina para producir P2 y las cabezas.
    """
    fig, ax = plt.subplots(figsize=(15, 8.5), layout="constrained")

    def box(x, y, text, color, width=3.0, height=0.88):
        ax.add_patch(
            FancyBboxPatch(
                (x - width / 2, y - height / 2),
                width,
                height,
                boxstyle="round,pad=.04",
                facecolor=color,
                edgecolor="#94a3b8",
            )
        )
        ax.text(x, y, text, ha="center", va="center", fontsize=10.5)

    def arrow(start, end, label=None):
        ax.add_patch(
            FancyArrowPatch(
                start, end, arrowstyle="->", mutation_scale=14, color="#64748b"
            )
        )
        if label:
            x, y = (np.array(start) + np.array(end)) / 2
            if abs(start[0] - end[0]) < 0.01:
                ax.text(x - 0.2, y, label, ha="right", va="center", fontsize=9)
            else:
                ax.text(x, y + 0.12, label, ha="center", fontsize=9)

    box(2, 9, "RGB normalizado\n3 × 1024 × 1024", "#e2e8f0")
    ax.text(
        2,
        7.9,
        "ResNet18 preentrenado\nsin pooling global ni clasificador",
        ha="center",
        fontsize=10,
    )
    arrow((2, 8.5), (2, 8.25))
    arrow((2, 7.5), (2, 6.99))
    levels = [
        ("C2 · layer1", 64, 256, 6.5),
        ("C3 · layer2", 128, 128, 4.9),
        ("C4 · layer3", 256, 64, 3.3),
        ("C5 · layer4", 512, 32, 1.7),
    ]
    ax.text(
        6.6,
        8.1,
        "FPN descendente · ancho 128\nsuma lateral + upsample ×2",
        ha="center",
        fontsize=11,
        weight="bold",
    )
    for index, (name, channels, side, y) in enumerate(levels):
        box(2, y, f"{name}\n{channels} × {side} × {side}", "#dbeafe")
        box(6.6, y, f"M{index + 2}\n128 × {side} × {side}", "#d1fae5", width=2.8)
        arrow((3.55, y), (5.15, y), "Conv 1×1")
        if index < 3:
            arrow((2, y - 0.49), (2, levels[index + 1][3] + 0.49))
        if index > 0:
            arrow((6.6, y + 0.49), (6.6, levels[index - 1][3] - 0.49), "×2")
    box(10.2, 6.5, "P2 · 128 × 256 × 256\nConv 3×3 + GN + ReLU", "#d1fae5", width=3.1)
    arrow((8.05, 6.5), (8.6, 6.5))
    box(
        14.1,
        7.9,
        "Heatmap · 1 × 256 × 256\n3×3 → GN → ReLU → 1×1\nSigmoid para probabilidades",
        "#ffedd5",
        width=3.5,
        height=1.2,
    )
    box(
        14.1,
        4.9,
        "Offsets · 2 × 256 × 256\n3×3 → GN → ReLU → 1×1\nSalida lineal (dx, dy)",
        "#ffedd5",
        width=3.5,
        height=1.2,
    )
    arrow((11.8, 6.65), (12.3, 7.6))
    arrow((11.8, 6.3), (12.3, 5.2))
    ax.text(
        13.5,
        2.4,
        "Máximos + offsets → puntos del recorte\n→ foto original → fusión de duplicados\n→ asociación 3D con cámara y superficie",
        ha="center",
        va="center",
        fontsize=11,
        bbox={"facecolor": "#f1f5f9", "edgecolor": "#94a3b8", "pad": 12},
    )
    ax.text(
        8.1,
        0.45,
        "Propuesta arquitectónica · dimensiones esperadas (batch omitido) · sin forward ni entrenamiento",
        ha="center",
        fontsize=10,
        color="#64748b",
    )
    ax.set(
        xlim=(0, 16.2),
        ylim=(0, 10),
        title="Modelo propuesto: ResNet18 + FPN + heatmap y offsets (stride 4)",
    )
    ax.axis("off")
    return fig


def geometry_figure():
    """Esquema conceptual: la cercanía en 2D no garantiza la superficie correcta."""
    fig, ax = plt.subplots(figsize=(10, 4.3), layout="constrained")
    camera = np.array([0.0, 0.0])
    ax.scatter(*camera, c=COLORS["ink"], s=110, marker=">")
    ax.text(-0.1, -0.45, "Cámara", ha="center")
    ax.plot([4, 4], [-0.2, 0.9], lw=14, color="#94a3b8", solid_capstyle="butt")
    ax.plot([7, 7], [-1.2, 2.3], lw=14, color="#cbd5e1", solid_capstyle="butt")
    for target, color, label in [
        (np.array([4.0, 0.55]), COLORS["green"], "Punto sobre daño → barra frontal"),
        (np.array([7.0, 1.9]), COLORS["orange"], "Píxel cercano → pasa por el hueco"),
    ]:
        ax.plot([0, target[0]], [0, target[1]], color=color, lw=2, label=label)
        ax.scatter(*target, c=color, s=80)
    ax.text(4, -0.65, "Perfil frontal", ha="center")
    ax.text(7, -1.6, "Otra superficie / fondo", ha="center")
    ax.set(
        xlim=(-0.5, 8.5),
        ylim=(-2, 2.8),
        title="Esquema geométrico · no es la reconstrucción de T02",
    )
    ax.legend(loc="upper left")
    ax.axis("off")
    return fig
