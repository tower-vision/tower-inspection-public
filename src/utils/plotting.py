"""Gráficos del EDA y de los experimentos de segmentación."""

import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from matplotlib.patches import FancyBboxPatch, Patch, Polygon, Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter
from PIL import Image

from src.cropping import CropConfig, Cropper
from src.cropping.geometry import cut_window, grid_windows, transform_box, xywh_to_xyxy
from src.cropping.labels import load_annotations, window_labels
from src.cropping.structure import load_structure_mask, prepare_mask


def _load_example(example, images_dir, masks_dir):
    """Carga la foto, la máscara SAM y las cajas xyxy del ejemplo."""
    image_path = images_dir / example["file_name"]
    with Image.open(image_path) as photo:
        image = np.asarray(photo.convert("RGB"))
    mask = load_structure_mask(
        Path(example["file_name"]), masks_dir, example["tower_id"]
    )
    mask, _ = prepare_mask(mask, image.shape[:2])
    if mask is None:
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
    boxes = [xywh_to_xyxy(box) for box in example["objects"]["bbox"]]
    return image, mask, boxes


def _select_crop(image, mask, boxes, cfg):
    """Prepara la grilla y elige para visualizar la ventana con más cajas."""
    cropper = Cropper(CropConfig(**cfg["crop"]))
    windows = cropper.plan(image.shape[:2], mask).windows
    training = cfg["training"]
    labels = [
        window_labels(boxes, w, training["min_area_keep"], training["min_side"])
        for w in windows
    ]
    index = int(np.argmax([len(item[0]) for item in labels]))
    return windows, windows[index], labels[index][0]


def _boxes(ax, boxes, color="lime"):
    """Dibuja cajas xyxy en píxeles."""
    for x1, y1, x2, y2 in boxes:
        ax.add_patch(
            Rectangle(
                (x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=2
            )
        )


def plot_synthetic_batch(synthetic_dir, n=6):
    """Muestra hasta n imágenes sintéticas al azar con sus cajas y etiquetas."""
    if n < 1:
        raise ValueError("n debe ser positivo.")
    synthetic_dir = Path(synthetic_dir)
    records = list(
        load_annotations(synthetic_dir / "synthetic_annotations.jsonl").values()
    )
    count = min(n, len(records))
    if not count:
        return
    cols = min(3, count)
    rows = (count + cols - 1) // cols
    fig, axes = plt.subplots(
        rows, cols, figsize=(5 * cols, 4.5 * rows),
        layout="constrained", squeeze=False,
    )
    for ax, record in zip(axes.flat, random.sample(records, count)):
        with Image.open(synthetic_dir / record["file_name"]) as image:
            ax.imshow(image.convert("RGB"))
        for x, y, w, h in record["objects"]["bbox"]:
            ax.add_patch(
                Rectangle((x, y), w, h, fill=False, edgecolor="lime", linewidth=2)
            )
            ax.text(x, y, "coating_loss", color="lime", fontsize=8, va="bottom")
        ax.set_title(
            f"{Path(record['file_name']).stem} · {len(record['objects']['bbox'])} cajas",
            fontsize=9,
        )
    for ax in axes.flat:
        ax.axis("off")
    plt.show()


def plot_splits(ann, masks_dir, split_towers):
    """Cuenta inventario de detección y máscaras por torre, coloreados por split."""
    tower_split = {
        tower: split for split, towers in split_towers.items() for tower in towers
    }
    det = pd.DataFrame(ann.values())
    det["revisadas"] = det["status"].eq("reviewed")
    det["cajas"] = det["objects"].map(lambda obj: len(obj["bbox"]))
    summary = det.groupby("tower_id").agg(
        detección=("file_name", "size"),
        revisadas=("revisadas", "sum"),
        cajas=("cajas", "sum"),
    )
    mask_counts = pd.Series(
        [p.parent.name for p in masks_dir.glob("*/*.png")] if masks_dir else [],
        dtype=str,
    ).value_counts()
    summary["máscaras"] = mask_counts.reindex(summary.index, fill_value=0)
    summary.insert(
        0, "split", summary.index.map(lambda tower: tower_split.get(tower, "fuera"))
    )
    palette = {
        "train": "#377eb8",
        "val": "#ff9f43",
        "test": "#4daf4a",
        "fuera": "#aaaaaa",
    }
    colors = summary["split"].map(palette)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), layout="constrained")
    for ax, column in zip(axes, ["detección", "máscaras"]):
        bars = ax.bar(summary.index, summary[column], color=colors)
        ax.bar_label(bars, padding=3)
        ax.set(title=column.capitalize(), ylabel="Imágenes")
        ax.set_ylim(0, max(summary[column].max(), 1) * 1.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(handles=[Patch(color=c, label=s) for s, c in palette.items()])
    plt.show()


def plot_pipeline(window=1024, stride=768):
    """Une detección y reconstrucción mediante correspondencias 2D–3D."""
    fig, ax = plt.subplots(figsize=(14, 4.8), layout="constrained")
    nodes = [
        (0, 1, "Fotos originales\nvistas solapadas", "#eaf2f8"),
        (1.8, 2, "Segmentación\nstructure", "#eaf2f8"),
        (3.6, 2, f"Recortes {window}²\npaso {stride}", "#eaf2f8"),
        (5.4, 2, "Detección 2D\ncoating_loss\ncajas → foto original", "#eaf2f8"),
        (1.8, 0, "SIFT\nmatching entre vistas", "#eaf6ed"),
        (3.6, 0, "COLMAP / SfM\nposes + triangulación", "#eaf6ed"),
        (5.4, 0, "Nube 3D + cámaras\nMVS / malla opcional", "#eaf6ed"),
        (7.3, 1, "Match 2D ↔ 3D\npunto visible en caja\n(misma vista)", "#fff2d5"),
        (9.2, 1, "Defecto en 3D\npunto + vistas", "#fff2d5"),
    ]
    patches = []
    for x, y, text, color in nodes:
        patch = FancyBboxPatch(
            (x - 0.7, y - 0.35),
            1.4,
            0.7,
            boxstyle="round,pad=0.09",
            facecolor=color,
            edgecolor="#617589",
        )
        ax.add_patch(patch)
        patches.append(patch)
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=9,
        )
    for source, target in [
        (0, 1),
        (1, 2),
        (2, 3),
        (0, 4),
        (4, 5),
        (5, 6),
        (3, 7),
        (6, 7),
        (7, 8),
    ]:
        ax.annotate(
            "",
            nodes[target][:2],
            nodes[source][:2],
            arrowprops=dict(
                arrowstyle="->",
                color="#555555",
                patchA=patches[source],
                patchB=patches[target],
                shrinkA=4,
                shrinkB=4,
            ),
        )
    ax.text(3.6, 2.7, "Segmentación y detección", ha="center", color="#377eb8")
    ax.text(3.6, -0.7, "Reconstrucción", ha="center", color="#39834a")
    ax.text(
        7.3,
        -0.55,
        "Asociación con calibración y pose de cámara",
        ha="center",
        fontsize=9,
        color="#666666",
    )
    ax.set(
        xlim=(-0.9, 10.1),
        ylim=(-1, 3),
        title="Pipeline propuesto · detección + reconstrucción → defecto en 3D",
    )
    ax.axis("off")
    plt.show()


def plot_segmentation(example, images_dir, masks_dir):
    """Muestra RGB, máscara SAM anotada y superposición a la misma escala."""
    image, mask, _ = _load_example(example, images_dir, masks_dir)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    axes[0].imshow(image)
    axes[1].imshow(mask > 0, cmap="gray", vmin=0, vmax=1)
    axes[2].imshow(image)
    overlay = np.zeros((*mask.shape, 4))
    overlay[mask > 0] = (0.1, 0.8, 0.5, 0.45)
    axes[2].imshow(overlay)
    h, w = image.shape[:2]
    for ax, title in zip(
        axes, [f"RGB · {w} × {h}", "Máscara SAM (anotación)", "Estructura sobre RGB"]
    ):
        ax.set_title(title)
        ax.axis("off")
    plt.show()


def plot_crops(example, images_dir, masks_dir, cfg):
    """Dibuja la grilla por máscara y un recorte con sus cajas transformadas."""
    image, mask, boxes = _load_example(example, images_dir, masks_dir)
    windows, selected, _ = _select_crop(image, mask, boxes, cfg)
    window, stride = cfg["crop"]["window"], cfg["crop"]["stride"]
    min_area_keep, min_side = (
        cfg["training"]["min_area_keep"],
        cfg["training"]["min_side"],
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    height, width = image.shape[:2]
    axes[0].imshow(image)
    for w in grid_windows(width, height, window, stride):
        axes[0].add_patch(
            Rectangle(
                (w.x0, w.y0),
                w.width,
                w.height,
                fill=False,
                edgecolor="#bbbbbb",
                linewidth=0.7,
            )
        )
    for w in windows:
        axes[0].add_patch(
            Rectangle(
                (w.x0, w.y0),
                w.width,
                w.height,
                fill=False,
                edgecolor="#40c878",
                linewidth=1.2,
            )
        )
    axes[0].add_patch(
        Rectangle(
            (selected.x0, selected.y0),
            selected.width,
            selected.height,
            fill=False,
            edgecolor="cyan",
            linewidth=3,
        )
    )
    axes[0].set_title(f"SAHI por estructura · {len(windows)} ventanas")
    # Mantener el encuadre original aunque haya padding en alguna ventana.
    axes[0].set(xlim=(-0.5, width - 0.5), ylim=(height - 0.5, -0.5))
    axes[1].imshow(cut_window(image, selected))
    colors = {"full": "lime", "truncated": "gold", "reject": "magenta"}
    for box in boxes:
        transformed = transform_box(box, selected, min_area_keep, min_side)
        if transformed is None:
            continue
        status = transformed[4]
        # Dibujar la intersección incluso cuando sería rechazada en train.
        x1, y1, x2, y2 = box
        visible = (
            max(x1 - selected.x0, 0),
            max(y1 - selected.y0, 0),
            min(x2 - selected.x0, selected.width),
            min(y2 - selected.y0, selected.height),
        )
        _boxes(axes[1], [visible], colors[status])
    axes[1].set_title(
        f"Recorte {selected.output_width} × {selected.output_height}"
        f" · origen ({selected.x0}, {selected.y0})"
    )
    axes[0].legend(
        handles=[
            Patch(color="#40c878", label="Toca estructura"),
            Patch(color="cyan", label="Ejemplo ampliado"),
        ],
        loc="lower left",
        fontsize=8,
    )
    axes[1].legend(
        handles=[
            Patch(color=colors[s], label=label)
            for s, label in [
                ("full", "Completa"),
                ("truncated", "Truncada válida"),
                ("reject", "Parcial rechazada"),
            ]
        ],
        loc="lower left",
        fontsize=8,
    )
    for ax in axes:
        ax.axis("off")
    plt.show()


def plot_model_inputs(example, images_dir, masks_dir, cfg, imgsz=1024):
    """Muestra entradas RGB / 255 y etiquetas del recorte, sin inferencia."""
    imgsz = imgsz or 1024
    image, mask, boxes = _load_example(example, images_dir, masks_dir)
    _, selected, labels = _select_crop(image, mask, boxes, cfg)
    crop = cut_window(image, selected)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6), layout="constrained")
    for ax, rgb, title in zip(
        axes, [image, crop], ["Segmentación / detección base", "Detección con recortes"]
    ):
        height, width = rgb.shape[:2]
        scale = imgsz / max(height, width)
        resized = cv2.resize(rgb, (round(width * scale), round(height * scale)))
        dh, dw = imgsz - resized.shape[0], imgsz - resized.shape[1]
        square = cv2.copyMakeBorder(
            resized,
            dh // 2,
            dh - dh // 2,
            dw // 2,
            dw - dw // 2,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        tensor = square.transpose(2, 0, 1)[None].astype(np.float32) / 255
        ax.imshow(tensor[0].transpose(1, 2, 0))
        ax.set_title(f"{title}\nRGB float32 · {tensor.shape} · [0, 1]", fontsize=10)
        ax.axis("off")
    plt.show()
    print("Etiquetas de detección del recorte:")
    display(
        pd.DataFrame(
            [line.split() for line in labels], columns=["clase", "xc", "yc", "w", "h"]
        )
    )


def load_segmentation_runs(weights_dir):
    """Lee historiales completos y métricas de los checkpoints locales best.pt."""
    import torch

    runs = {}
    for weights in sorted(Path(weights_dir).rglob("best.pt")):
        checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
        name = Path(checkpoint["train_args"]["model"]).stem.replace("-seg", "").upper()
        runs[name] = {
            "weights": weights,
            "history": pd.DataFrame(checkpoint["train_results"]),
            "metrics": checkpoint["train_metrics"],
        }
        del checkpoint
    if not runs:
        raise FileNotFoundError(
            f"No se encontraron checkpoints best.pt en {weights_dir}"
        )
    return runs


_SEGMENTATION_COLORS = {
    "YOLO11L": "#0f766e",
    "YOLO11X": "#4f6edb",
    "YOLO26L": "#d59824",
    "YOLO26X": "#d76683",
}


def _style_segmentation_axis(ax, grid_axis="y"):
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
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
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
        for col, (loss, title) in enumerate(
            [("seg", "Segmentación"), ("box", "Cajas"), ("cls", "Clasificación")]
        ):
            ax = axes[row, col]
            _style_segmentation_axis(ax)
            for name, run in runs.items():
                history = run["history"]
                values = history[f"{split}/{loss}_loss"]
                color = _SEGMENTATION_COLORS[name]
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
        ncol=4,
        frameon=False,
        fontsize=9,
        handlelength=2,
    )
    plt.show()


def plot_segmentation_metrics(runs):
    """Compara y ordena las métricas de máscaras guardadas en cada best.pt."""
    columns = {
        "Precisión": "metrics/precision(M)",
        "Recall": "metrics/recall(M)",
        "mAP50": "metrics/mAP50(M)",
        "mAP50-95": "metrics/mAP50-95(M)",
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
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.6))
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
        "Máscaras · validación de best.pt · orden por mAP50–95",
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
    colors = [_SEGMENTATION_COLORS[name] for name in metrics.index]
    for ax, metric in zip(axes.flat, columns):
        _style_segmentation_axis(ax, grid_axis="x")
        values = metrics[metric]
        bars = ax.barh(metrics.index, values, height=0.5, color=colors)
        ax.bar_label(
            bars,
            labels=[f"{v:.3%}" for v in values],
            padding=7,
            fontsize=10,
            color="#334155",
        )
        ax.invert_yaxis()
        ax.set_xlim(0, values.max() * 1.3)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        title = "mAP50–95 · selección" if metric == "mAP50-95" else metric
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
        metrics.style.format("{:.5f}").apply(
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
    confidence=0.55,
    seed=42,
    device="cpu",
):
    """Galería reproducible con contornos y confianza por máscara e imagen."""
    if n < 1:
        raise ValueError("n debe ser al menos 1.")
    extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
    images = sorted(
        p
        for p in Path(images_dir).rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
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
