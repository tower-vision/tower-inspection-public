"""Gráficos de los experimentos de segmentación de estructura."""

import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from matplotlib.patches import Patch, Polygon
from matplotlib.ticker import MaxNLocator, PercentFormatter
from PIL import Image


def load_segmentation_runs(weights_dir):
    """Lee los checkpoints YOLO de segmentación."""
    return _load_yolo_runs(weights_dir)


def _load_yolo_runs(weights_dir):
    """Lee historiales completos y métricas de los checkpoints locales best.pt."""
    import torch

    runs = {}
    for weights in sorted(Path(weights_dir).rglob("best.pt")):
        checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
        args = checkpoint["train_args"]
        name = Path(args["model"]).stem.replace("-seg", "").upper()
        runs[name] = {
            "weights": weights,
            "data": args["data"],
            "imgsz": args["imgsz"],
            "history": pd.DataFrame(checkpoint["train_results"]),
            "metrics": checkpoint["train_metrics"],
        }
        del checkpoint
    if not runs:
        raise FileNotFoundError(
            f"No se encontraron checkpoints best.pt en {weights_dir}"
        )
    return runs


_YOLO_COLORS = {
    "YOLO11M": "#9333ea",
    "YOLO11L": "#0f766e",
    "YOLO11X": "#4f6edb",
    "YOLO26M": "#c2410c",
    "YOLO26L": "#d59824",
    "YOLO26X": "#d76683",
    "RF-DETR Small": "#0284c7",
    "RF-DETR Medium": "#475569",
    "RF-DETR Large": "#65a30d",
}


def _style_yolo_axis(ax, grid_axis="y"):
    """Estilo común de las comparaciones, sin cambiar los gráficos del EDA."""
    ax.set_facecolor("#f7f9fc")
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color="#e2e8f0", linewidth=0.8)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors="#64748b", labelsize=9, length=0, pad=7)
    ax.xaxis.label.set_color("#64748b")
    ax.yaxis.label.set_color("#64748b")


def plot_segmentation_losses(runs, smooth=5):
    """Compara losses originales y medias móviles en train y validación."""
    _plot_yolo_losses(
        runs, [("seg", "Segmentación"), ("box", "Cajas"), ("cls", "Clasificación")],
        smooth,
    )


def _plot_yolo_losses(runs, losses, smooth):
    fig, axes = plt.subplots(
        2, len(losses), figsize=(4.4 * len(losses), 7), sharex=True, squeeze=False
    )
    fig.subplots_adjust(
        left=0.06, right=0.98, top=0.81, bottom=0.09, hspace=0.42, wspace=0.25
    )
    fig.suptitle(
        "Evolución del entrenamiento",
        x=0.06,
        y=0.98,
        ha="left",
        fontsize=18,
        fontweight="bold",
        color="#1e293b",
    )
    fig.text(
        0.06,
        0.91,
        f"Media móvil de {smooth} épocas · valores originales en transparente",
        fontsize=10,
        color="#64748b",
    )
    for row, (split, split_title) in enumerate(
        [("train", "Entrenamiento"), ("val", "Validación")]
    ):
        for col, (loss, title) in enumerate(losses):
            ax = axes[row, col]
            _style_yolo_axis(ax)
            for name, run in runs.items():
                history = run["history"]
                values = history[f"{split}/{loss}_loss"]
                color = _YOLO_COLORS[name]
                average = values.rolling(smooth, min_periods=1).mean()
                ax.plot(
                    history["epoch"], values, color=color, alpha=0.18, linewidth=0.8
                )
                ax.plot(history["epoch"], average, color=color, label=name, linewidth=2)
                ax.scatter(
                    history["epoch"].iloc[-1],
                    average.iloc[-1],
                    color=color,
                    s=16,
                    zorder=3,
                )
            ax.set_title(
                f"{title} · {split_title}",
                loc="left",
                pad=12,
                fontsize=11,
                fontweight="bold",
                color="#334155",
            )
            ax.set_xlabel("Época" if row else "")
            ax.set_ylabel("Loss" if col == 0 else "")
            ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.margins(x=0.03)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.99),
        ncol=min(4, len(losses) + 1),
        frameon=False,
        fontsize=9,
        handlelength=2,
    )
    plt.show()


def plot_segmentation_metrics(runs):
    """Compara y ordena las métricas de máscaras guardadas en cada best.pt."""
    return _plot_yolo_metrics(runs, "M", "Máscaras")


def _plot_yolo_metrics(runs, target, title, checkpoint_label="best.pt", split="val"):
    columns = {
        "Precisión": f"metrics/precision({target})",
        "Recall": f"metrics/recall({target})",
        "mAP50": f"metrics/mAP50({target})",
        "mAP50-95": f"metrics/mAP50-95({target})",
    }
    metrics = pd.DataFrame.from_dict(
        {
            name: {label: run["metrics"][key] for label, key in columns.items()}
            for name, run in runs.items()
        },
        orient="index",
    ).sort_values("mAP50-95", ascending=False)
    metrics.index.name = "Modelo"
    best_name = metrics["mAP50-95"].idxmax()
    fig, axes = plt.subplots(2, 2, figsize=(12, max(6.6, 0.6 * len(metrics) + 2)))
    fig.subplots_adjust(
        left=0.11, right=0.97, top=0.8, bottom=0.08, hspace=0.55, wspace=0.35
    )
    fig.suptitle(
        "Comparación de modelos",
        x=0.04,
        y=0.98,
        ha="left",
        fontsize=18,
        fontweight="bold",
        color="#1e293b",
    )
    fig.text(
        0.04,
        0.91,
        f"{title} · {'train real' if split == 'train' else 'validación'} "
        f"del {checkpoint_label} · orden por mAP50–95",
        fontsize=10,
        color="#64748b",
    )
    fig.text(
        0.97,
        0.96,
        f"Mayor mAP50–95: {best_name}",
        ha="right",
        fontsize=11,
        fontweight="bold",
        color="#0f766e",
    )
    colors = [_YOLO_COLORS[name] for name in metrics.index]
    for ax, metric in zip(axes.flat, columns):
        _style_yolo_axis(ax, grid_axis="x")
        values = metrics[metric]
        bars = ax.barh(metrics.index, values, height=0.5, color=colors)
        ax.bar_label(
            bars,
            labels=[f"{v:.3%}" if pd.notna(v) else "—" for v in values],
            padding=7,
            fontsize=10,
            color="#334155",
        )
        ax.invert_yaxis()
        ax.set_xlim(0, values.max() * 1.3)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.xaxis.set_major_formatter(
            PercentFormatter(1, decimals=2 if target == "B" else 0)
        )
        title = (
            "mAP50–95 · selección" if metric == "mAP50-95" and split == "val"
            else metric
        )
        ax.set_title(
            title, loc="left", pad=14, fontsize=12, fontweight="bold", color="#334155"
        )
        if metric == "mAP50-95":
            ax.set_facecolor("#edf7f3")
        for label in ax.get_yticklabels():
            if label.get_text() == best_name:
                label.set_fontweight("bold")
                label.set_color("#0f766e")
    plt.show()
    display(
        metrics.style.format("{:.5f}", na_rep="—").apply(
            lambda row: (
                [
                    "background-color: #edf7f3; font-weight: 600"
                    if row.name == best_name
                    else ""
                ]
                * len(row)
            ),
            axis=1,
        )
    )
    return metrics


def plot_segmentation_predictions(
    model,
    images_dir,
    n=6,
    imgsz=1024,
    confidence=0.25,
    seed=42,
    device="cpu",
    *,
    towers=None,
):
    """Galería reproducible con contornos y confianza por máscara e imagen."""
    if n < 1:
        raise ValueError("n debe ser al menos 1.")
    extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
    if towers is not None:
        towers = set(towers)
    prefixes = tuple(f"{tower}_" for tower in (towers or ()))
    images = sorted(
        p
        for p in Path(images_dir).rglob("*")
        if p.is_file()
        and p.suffix.lower() in extensions
        and (towers is None or p.name.startswith(prefixes) or p.parent.name in towers)
    )
    if len(images) < n:
        raise ValueError(
            f"Se necesitan {n} imágenes en {images_dir}; hay {len(images)}."
        )
    sample = random.Random(seed).sample(images, n)
    columns = min(n, 3)
    rows = (n + columns - 1) // columns
    width = max(6, 4.4 * columns)
    aspects = []
    for path in sample:
        with Image.open(path) as photo:
            aspects.append(photo.height / photo.width)
    panel_width = width * 0.93 / (columns + 0.12 * (columns - 1))
    row_heights = [
        panel_width * max(aspects[start:start + columns])
        for start in range(0, n, columns)
    ]
    gap = 0.7
    height = sum(row_heights) + gap * (rows - 1) + 1.9
    fig, axes = plt.subplots(
        rows, columns, figsize=(width, height), squeeze=False,
        gridspec_kw={"height_ratios": row_heights},
        facecolor="#f7f9fc",
    )
    fig.subplots_adjust(
        left=0.035, right=0.965, bottom=0.5 / height,
        top=1 - 1.4 / height,
        hspace=gap / np.mean(row_heights), wspace=0.12,
    )
    fig.suptitle(
        "Predicciones de segmentación",
        x=0.035, y=1 - 0.18 / height, ha="left", va="top",
        fontsize=18, fontweight="bold", color="#1e293b",
    )
    fig.text(
        0.035, 1 - 0.63 / height,
        f"{n} {'imagen' if n == 1 else 'imágenes'} · "
        f"confianza ≥ {confidence:.0%} · entrada {imgsz} px",
        fontsize=10, color="#64748b", va="top",
    )
    fig.legend(
        handles=[Patch(
            facecolor=(0.08, 0.72, 0.65, 0.24), edgecolor="#2dd4bf",
            label="Estructura predicha",
        )],
        loc="upper left", bbox_to_anchor=(0.03, 1 - 0.86 / height),
        frameon=False, fontsize=9, labelcolor="#475569", borderaxespad=0,
    )
    for ax in axes.flat:
        ax.axis("off")
    for index, (ax, path) in enumerate(zip(axes.flat, sample), start=1):
        predictions = model.predict(
            image=path,
            confidence=confidence,
            imgsz=imgsz,
            device=device,
            save=False,
            verbose=False,
        )
        with Image.open(path) as photo:
            ax.imshow(photo.convert("RGB"))
            image_width, image_height = photo.size
        # Fija los límites para que los polígonos no alteren el encuadre.
        ax.set_xlim(-0.5, image_width - 0.5)
        ax.set_ylim(image_height - 0.5, -0.5)
        ax.set_anchor("N")
        for prediction in predictions:
            ax.add_patch(
                Polygon(
                    prediction.polygon,
                    closed=True,
                    facecolor=(0.08, 0.72, 0.65, 0.24),
                    edgecolor="#2dd4bf",
                    linewidth=1.25,
                    joinstyle="round",
                )
            )
            x, y = np.mean(prediction.polygon, axis=0)
            ax.text(
                x, y, f"{prediction.confidence:.1%}",
                ha="center", va="center", fontsize=8, fontweight="bold",
                color="white", zorder=5, clip_on=True,
                bbox=dict(
                    boxstyle="round,pad=0.3", facecolor="#0f172a",
                    edgecolor="#2dd4bf", linewidth=0.8, alpha=0.9,
                ),
            )
        count = len(predictions)
        name = path.name
        if len(name) > 34:
            name = f"{name[:18]}…{name[-13:]}"
        ax.set_title(
            f"{index:02d}  {name}", loc="left", pad=10,
            fontsize=9, fontweight="bold", color="#334155",
        )
        ax.text(
            0.035, 0.965,
            f"{count} máscara{'s' if count != 1 else ''}" if count else "Sin máscaras",
            transform=ax.transAxes, va="top", fontsize=9,
            fontweight="bold", color="white",
            bbox=dict(
                boxstyle="round,pad=0.4", facecolor="#0f172a",
                edgecolor="none", alpha=0.85,
            ),
        )
        detail = (
            f"Confianza media {np.mean([p.confidence for p in predictions]):.1%}"
            if count else "Sin predicciones sobre el umbral"
        )
        ax.text(
            0, -0.035, detail, transform=ax.transAxes, va="top",
            fontsize=9, color="#0f766e" if count else "#64748b",
        )
    plt.show()
