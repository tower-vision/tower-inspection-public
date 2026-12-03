"""Figuras e inventario de Center Voting a partir de anotaciones de puntos."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from config.dataset import EXCLUDED_TOWERS

COLORS = {"blue": "#2563eb", "orange": "#ea580c", "green": "#059669", "ink": "#172b4d"}


def load_context(root):
    """Carga las anotaciones locales de centros de las torres incluidas."""
    manifest = Path(root) / "data/annotations/center_detection/metadata_center.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    return [row for row in rows if row["tower_id"] not in EXCLUDED_TOWERS]


def inventory(records):
    rows = [
        {
            "torre": record["tower_id"],
            "split": record["split"],
            "fotos": 1,
            "centros": len(record["objects"]["center"]),
        }
        for record in records
    ]
    return pd.DataFrame(rows).groupby(["split", "torre"]).sum()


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
        "Celdas sobre el umbral + offsets → votos\n→ foto original → fusión de duplicados\n→ asociación 3D con cámara y superficie",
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
        title="Center Voting: ResNet18, FPN y offsets (stride 4)",
    )
    ax.axis("off")
    return fig
