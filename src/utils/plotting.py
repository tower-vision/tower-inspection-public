"""Visualizaciones de los experimentos de segmentación y detección."""

import random
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from matplotlib.lines import Line2D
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
}


def _style_metric_axis(ax, grid_axis="y"):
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
        runs,
        [("seg", "Segmentación"), ("box", "Cajas"), ("cls", "Clasificación")],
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
            _style_metric_axis(ax)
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
        _style_metric_axis(ax, grid_axis="x")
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
            "mAP50–95 · selección"
            if metric == "mAP50-95" and split == "val"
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
    """Galería reproducible con contornos y confianza por máscara e imagen.

    images_dir puede ser una carpeta o una lista de rutas de imágenes.
    """
    if n < 1:
        raise ValueError("n debe ser al menos 1.")
    extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
    if towers is not None:
        towers = set(towers)
    prefixes = tuple(f"{tower}_" for tower in (towers or ()))
    if isinstance(images_dir, (list, tuple)):
        images = sorted(Path(p) for p in images_dir)
        images_dir = "la lista"
    else:
        images = sorted(
            p
            for p in Path(images_dir).rglob("*")
            if p.is_file()
            and p.suffix.lower() in extensions
            and (
                towers is None or p.name.startswith(prefixes) or p.parent.name in towers
            )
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
        panel_width * max(aspects[start : start + columns])
        for start in range(0, n, columns)
    ]
    gap = 0.7
    height = sum(row_heights) + gap * (rows - 1) + 1.9
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(width, height),
        squeeze=False,
        gridspec_kw={"height_ratios": row_heights},
        facecolor="#f7f9fc",
    )
    fig.subplots_adjust(
        left=0.035,
        right=0.965,
        bottom=0.5 / height,
        top=1 - 1.4 / height,
        hspace=gap / np.mean(row_heights),
        wspace=0.12,
    )
    fig.suptitle(
        "Predicciones de segmentación",
        x=0.035,
        y=1 - 0.18 / height,
        ha="left",
        va="top",
        fontsize=18,
        fontweight="bold",
        color="#1e293b",
    )
    fig.text(
        0.035,
        1 - 0.63 / height,
        f"{n} {'imagen' if n == 1 else 'imágenes'} · "
        f"confianza ≥ {confidence:.0%} · entrada {imgsz} px",
        fontsize=10,
        color="#64748b",
        va="top",
    )
    fig.legend(
        handles=[
            Patch(
                facecolor=(0.08, 0.72, 0.65, 0.24),
                edgecolor="#2dd4bf",
                label="Estructura predicha",
            )
        ],
        loc="upper left",
        bbox_to_anchor=(0.03, 1 - 0.86 / height),
        frameon=False,
        fontsize=9,
        labelcolor="#475569",
        borderaxespad=0,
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
                x,
                y,
                f"{prediction.confidence:.1%}",
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold",
                color="white",
                zorder=5,
                clip_on=True,
                bbox=dict(
                    boxstyle="round,pad=0.3",
                    facecolor="#0f172a",
                    edgecolor="#2dd4bf",
                    linewidth=0.8,
                    alpha=0.9,
                ),
            )
        count = len(predictions)
        name = path.name
        if len(name) > 34:
            name = f"{name[:18]}…{name[-13:]}"
        ax.set_title(
            f"{index:02d}  {name}",
            loc="left",
            pad=10,
            fontsize=9,
            fontweight="bold",
            color="#334155",
        )
        ax.text(
            0.035,
            0.965,
            f"{count} máscara{'s' if count != 1 else ''}" if count else "Sin máscaras",
            transform=ax.transAxes,
            va="top",
            fontsize=9,
            fontweight="bold",
            color="white",
            bbox=dict(
                boxstyle="round,pad=0.4",
                facecolor="#0f172a",
                edgecolor="none",
                alpha=0.85,
            ),
        )
        detail = (
            f"Confianza media {np.mean([p.confidence for p in predictions]):.1%}"
            if count
            else "Sin predicciones sobre el umbral"
        )
        ax.text(
            0,
            -0.035,
            detail,
            transform=ax.transAxes,
            va="top",
            fontsize=9,
            color="#0f766e" if count else "#64748b",
        )
    plt.show()


_RUN_START = re.compile(r"^Ejecutando (\S+) \(center_detection\)\s*$", re.MULTILINE)
_RUN_END = re.compile(r"^Mejor checkpoint:\s+(\S+/best\.pt)\s*$", re.MULTILINE)
_NUMBER = r"[0-9.eE+-]+"
_EPOCH = re.compile(
    rf"^Epoch (\d+)/\d+\s+lr={_NUMBER}\s+train=({_NUMBER})"
    rf"\s+val=({_NUMBER})\s+f1=({_NUMBER})\s+fp/image=({_NUMBER})\s*$",
    re.MULTILINE,
)


def load_center_voting_histories(
    suite_dir: Path,
) -> dict[str, pd.DataFrame]:

    suite_dir = Path(suite_dir)
    histories = {}

    logs = [
        suite_dir / "training.log",
        *sorted(suite_dir.glob("*/training.log")),
    ]

    for log in logs:
        if not log.is_file():
            continue

        text = log.read_text(errors="replace")
        sections = _RUN_START.split(text)[1:]

        runs = list(zip(sections[::2], sections[1::2]))

        # Si el log pertenece a una corrida individual.
        if not runs and log.parent != suite_dir:
            runs = [(log.parent.name, text)]

        for name, section in runs:
            name = name.strip()
            run_dir = suite_dir / name

            # Aceptar cualquiera de los dos checkpoints.
            if not any(
                (run_dir / checkpoint).is_file()
                for checkpoint in ("best.pt", "last.pt")
            ):
                continue

            history = pd.DataFrame(
                [
                    (int(epoch), *map(float, values))
                    for epoch, *values in _EPOCH.findall(section)
                ],
                columns=[
                    "Época",
                    "Loss train",
                    "Loss val",
                    "F1",
                    "FP por recorte",
                ],
            ).set_index("Época")

            if history.empty:
                continue

            if history.index.tolist() != list(range(1, len(history) + 1)):
                print(f"Advertencia: historial irregular en {name}")
                continue

            histories[name] = history

    if not histories:
        raise FileNotFoundError(
            f"No se encontraron historiales válidos en {suite_dir}. "
            "Verificar la existencia y el formato de los training.log."
        )

    return histories


def summarize_center_voting_runs(histories: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Resume la época con mayor F1 registrado y menor pérdida en caso de empate."""
    rows = []
    for name, history in histories.items():
        best = history.sort_values(["F1", "Loss val"], ascending=[False, True]).iloc[0]
        rows.append(
            {
                "Experimento": name,
                "Épocas": int(history.index[-1]),
                "Mejor época": int(best.name),
                "F1": best["F1"],
                "FP por recorte": best["FP por recorte"],
            }
        )
    summary = (
        pd.DataFrame(rows).set_index("Experimento").sort_values("F1", ascending=False)
    )
    baseline = "00_resnet18_baseline"
    if baseline in summary.index:
        summary["Δ F1 vs. baseline (pp)"] = (
            summary["F1"] - summary.at[baseline, "F1"]
        ) * 100
    return summary


_CENTER_VOTING_LABELS = {
    "00_resnet18_baseline": "ResNet18 base",
    "01_resnet18_synthetic_25": "ResNet18 + sintéticos",
    "02_resnet18_augmentations": "ResNet18 + aumentos",
    "03_resnet18_focal_gamma_0": "ResNet18 · gamma = 0",
    "04_resnet18_layer3_layer4": "ResNet18 · capas 3 y 4",
    "05_regnet_y_1_6gf_baseline": "RegNet-Y 1.6GF",
    "06_resnet18_scale_only": "ResNet18 · solo escala",
    "07_resnet18_heads_only": "ResNet18 · solo cabezas",
}
_CENTER_VOTING_COLORS = (
    "#475569",
    "#0f766e",
    "#2563eb",
    "#b45309",
    "#7e22ce",
    "#be185d",
    "#0369a1",
    "#78350f",
)
_CENTER_VOTING_MARKERS = (
    ("Acierto", "o", "#4ade80"),
    ("Falso positivo", "o", "#fb7185"),
    ("Centro omitido", "+", "#fde047"),
)


def _center_voting_label(name):
    return _CENTER_VOTING_LABELS.get(name, name.replace("_", " "))


def _style_center_voting_history_summary(summary):
    """Formatea el ranking y resalta los mejores resultados de cada métrica."""
    return (
        summary.rename(index=_center_voting_label)
        .style.format(
            {
                "F1": "{:.2%}",
                "FP por recorte": "{:.2f}",
                "Δ F1 vs. baseline (pp)": "{:+.2f}",
            }
        )
        .highlight_max(subset=["F1"], props="font-weight: bold; color: #0f766e;")
        .highlight_min(
            subset=["FP por recorte"], props="font-weight: bold; color: #0f766e;"
        )
        .set_properties(padding="5px 10px")
    )


def plot_center_voting_history_comparison(histories, summary):
    """Grafica el F1 por época y los falsos positivos de cada mejor época."""
    fig, (curve, tradeoff) = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.subplots_adjust(bottom=0.27, wspace=0.30)
    for i, name in enumerate(sorted(histories)):
        history = histories[name]
        best = summary.loc[name]
        color = _CENTER_VOTING_COLORS[i % len(_CENTER_VOTING_COLORS)]
        curve.plot(
            history.index, history["F1"], color=color, label=_center_voting_label(name)
        )
        curve.scatter(best["Mejor época"], best["F1"], color=color, s=35, zorder=3)
        tradeoff.scatter(
            best["FP por recorte"],
            best["F1"],
            color=color,
            edgecolors="white",
            linewidths=0.8,
            s=80,
            zorder=3,
        )

    for ax in (curve, tradeoff):
        _style_metric_axis(ax)
    curve.set(title="F1 por época", xlabel="Época", ylabel="F1 de validación")
    curve.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    curve.xaxis.set_major_locator(MaxNLocator(integer=True))
    tradeoff.set(
        title="F1 y falsos positivos en la mejor época",
        xlabel="Falsos positivos por recorte",
        ylabel="F1 de validación",
    )
    tradeoff.xaxis.set_major_locator(MaxNLocator(6))
    tradeoff.yaxis.set_major_locator(MaxNLocator(5))
    tradeoff.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    fig.legend(
        *curve.get_legend_handles_labels(),
        loc="lower center",
        ncols=3,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, 0.025),
    )
    plt.show()
    return fig


def evaluate_center_voting_suite(
    suite_dir,
    model,
    cropper,
    samples,
    confidence,
    merge_radius,
    match_radii=(10, 20),
    *,
    inference_confidence=None,
    n=None,
    seed=42,
    model_factory=None,
):
    """Evalúa un checkpoint por corrida (best.pt o last.pt) sobre fotos comunes.

    model_factory, si se proporciona, recibe la ruta del checkpoint y devuelve
    una arquitectura compatible, ubicada en el dispositivo correspondiente.
    No modifica los pesos del modelo original.
    """
    from copy import deepcopy

    import torch

    from src.utils.points import match_points

    suite_dir = Path(suite_dir)
    confidence = float(confidence)
    inference_confidence = (
        confidence if inference_confidence is None else float(inference_confidence)
    )
    if not 0 <= inference_confidence <= confidence <= 1:
        raise ValueError("Se requiere 0 <= inference_confidence <= confidence <= 1.")
    if np.isscalar(match_radii):
        match_radii = (match_radii,)
    match_radii = tuple(dict.fromkeys(match_radii))
    if not match_radii or any(not np.isfinite(r) or r <= 0 for r in match_radii):
        raise ValueError("Se necesita al menos un radio de matching positivo.")

    sample = _sample_center_voting(list(samples), n, seed)
    checkpoints = []
    for run_dir in sorted(suite_dir.iterdir()):
        if not run_dir.is_dir() or run_dir.name.startswith("."):
            continue
        for filename in ("best.pt", "last.pt"):
            checkpoint = run_dir / filename
            if checkpoint.is_file():
                checkpoints.append(checkpoint)
                break

    if not checkpoints:
        raise FileNotFoundError(f"No se encontraron best.pt ni last.pt en {suite_dir}")

    evaluation_model = deepcopy(model) if model_factory is None else None
    rows = []

    with torch.inference_mode():
        for checkpoint in checkpoints:
            name = checkpoint.parent.name
            print(f"Evaluando: {name} / {checkpoint.name}")
            if model_factory is not None:
                evaluation_model = model_factory(checkpoint)

            state_dict = torch.load(
                checkpoint, map_location="cpu", weights_only=True
            )
            try:
                evaluation_model.load_state_dict(state_dict, strict=True)
            except RuntimeError as exc:
                raise RuntimeError(
                    f"Arquitectura incompatible con {checkpoint}. "
                    "Usá model_factory para cargar arquitecturas distintas."
                ) from exc
            del state_dict
            evaluation_model.eval()

            predictions = predict_center_voting_samples(
                evaluation_model, cropper, sample,
                inference_confidence, merge_radius,
            )
            totals = {radius: np.zeros(3, dtype=np.int64) for radius in match_radii}

            for _, truth, _, detections in predictions:
                points = detections.loc[
                    detections["confidence"] >= np.float32(confidence), ["x", "y"]
                ].to_numpy()

                for radius in match_radii:
                    result = match_points(points, truth, radius)
                    totals[radius] += [result["tp"], result["fp"], result["fn"]]

            for radius, (tp, fp, fn) in totals.items():
                rows.append({
                    "Modelo": name,
                    "Checkpoint": checkpoint.name,
                    "Radio": radius,
                    "Fotos": len(sample),
                    "VP": int(tp),
                    "FP": int(fp),
                    "FN": int(fn),
                    "FP por foto": fp / len(sample),
                })
            del predictions
            if model_factory is not None:
                del evaluation_model

    summary = _add_center_voting_metrics(pd.DataFrame(rows))
    baseline = summary.loc[
        summary["Modelo"] == "00_resnet18_baseline"
    ].set_index("Radio")["F1"]
    if not baseline.empty:
        summary["Δ F1 vs. baseline (pp)"] = (
            summary["F1"] - summary["Radio"].map(baseline)
        ) * 100

    summary = summary.sort_values(
        ["Radio", "F1", "Precisión", "Modelo"],
        ascending=[True, False, False, True],
    ).reset_index(drop=True)
    summary.attrs.update(
        confidence=confidence,
        inference_confidence=inference_confidence,
        merge_radius=merge_radius,
    )
    return summary


def style_center_voting_summary(summary):
    """Formatea métricas y destaca mejores valores dentro de cada radio."""
    if "Radio" not in summary.columns:
        # Compatibilidad con los resúmenes históricos basados en logs.
        return _style_center_voting_history_summary(summary)

    table = summary.copy()
    table["Modelo"] = table["Modelo"].map(_center_voting_label)
    formats = {
        "F1": "{:.4f}",
        "Precisión": "{:.2%}",
        "Recall": "{:.2%}",
        "FP por foto": "{:.2f}",
        "Δ F1 vs. baseline (pp)": "{:+.2f}",
    }

    def highlight(data):
        styles = pd.DataFrame("", index=data.index, columns=data.columns)
        for _, group in data.groupby("Radio"):
            for metric in ("F1", "Precisión", "Recall"):
                best = group[metric].eq(group[metric].max())
                styles.loc[group.index[best], metric] = (
                    "font-weight: bold; color: #0f766e;"
                )
        return styles

    return (
        table.style.format(
            {key: value for key, value in formats.items() if key in table},
            na_rep="—",
        )
        .apply(highlight, axis=None)
        .set_properties(padding="5px 10px")
        .hide(axis="index")
    )


def plot_center_voting_comparison(summary, legacy_summary=None, *, match_radius=None):
    """Compara F1, precisión, recall y FP por foto de checkpoints evaluados.

    La llamada antigua (histories, summary) sigue disponible para logs reales.
    """
    if legacy_summary is not None:
        return plot_center_voting_history_comparison(summary, legacy_summary)

    if summary.empty:
        raise ValueError("El resumen de evaluación está vacío.")
    if match_radius is None:
        match_radius = summary["Radio"].min()

    data = summary.loc[summary["Radio"] == match_radius].copy()
    if data.empty:
        raise ValueError(f"No hay resultados para el radio {match_radius}.")

    data = data.sort_values("F1", ascending=False)
    labels = [
        f"{_center_voting_label(name)} [{checkpoint}]"
        for name, checkpoint in zip(data["Modelo"], data["Checkpoint"])
    ]
    palette = {
        name: _CENTER_VOTING_COLORS[i % len(_CENTER_VOTING_COLORS)]
        for i, name in enumerate(sorted(summary["Modelo"].unique()))
    }
    colors = [palette[name] for name in data["Modelo"]]
    positions = np.arange(len(data))
    fig, axes = plt.subplots(
        2, 2, figsize=(17, max(7, 1.0 * len(data) + 2)),
        layout="constrained",
    )
    confidence = summary.attrs.get("confidence")
    subtitle = f"Radio de matching: {match_radius:g} px"
    if confidence is not None:
        subtitle += f" · Confianza mínima: {confidence:.1%}"
    fig.suptitle(
        f"Comparación de modelos · Center Voting\\n{subtitle}",
        fontsize=16, fontweight="bold", color="#1e293b",
    )

    for ax, metric in zip(axes.flat, ("F1", "Precisión", "Recall", "FP por foto")):
        _style_metric_axis(ax, grid_axis="x")
        values = data[metric].to_numpy()
        bars = ax.barh(positions, values, height=0.6, color=colors)
        ax.set_yticks(positions, labels)
        ax.invert_yaxis()
        ax.set_title(metric, loc="left", fontsize=12, fontweight="bold")
        is_rate = metric != "FP por foto"
        ax.bar_label(
            bars, labels=[f"{v:.2%}" if is_rate else f"{v:.2f}" for v in values],
            padding=5, fontsize=9, color="#334155",
        )
        ax.set_xlim(0, max(values.max() * 1.25, 0.01 if is_rate else 1))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        if is_rate:
            ax.xaxis.set_major_formatter(PercentFormatter(1))
    plt.show()
    return fig


def plot_center_voting_suite(summary):
    """Compara F1 de todos los modelos para los radios de matching disponibles."""
    comparison = summary.pivot(index="Modelo", columns="Radio", values="F1")
    comparison = comparison.sort_values(comparison.columns.min(), ascending=True)
    labels = [_center_voting_label(name) for name in comparison.index]
    comparison.index = labels

    fig, ax = plt.subplots(
        figsize=(13, max(4, len(comparison) * 0.65 + 1)),
        layout="constrained",
    )
    _style_metric_axis(ax, grid_axis="x")
    comparison.plot.barh(ax=ax, width=0.75, colormap="viridis")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.4f", padding=4, fontsize=9)
    ax.set_title("Center Voting · F1 por radio de matching", fontweight="bold")
    ax.set_xlabel("F1")
    ax.set_ylabel("")
    ax.set_xlim(0, max(float(comparison.max().max()) * 1.25, 0.01))
    ax.legend(title="Radio (px)", frameon=False)
    plt.show()
    return fig


def _sample_center_voting(items, n, seed):
    if not items or (n is not None and n < 1):
        raise ValueError("Se necesita al menos una foto para evaluar Center Voting.")
    if n is None or n >= len(items):
        return items
    indices = np.random.default_rng(seed).choice(len(items), n, replace=False)
    return [items[index] for index in indices]


def predict_center_voting_samples(
    model, cropper, samples, confidence, merge_radius, *, n=None, seed=42
):
    """Predice centros en todas las fotos o en una muestra reproducible."""
    from tqdm.auto import tqdm

    from src.models.center_detection.inference import detect_centers

    return [
        (
            photo,
            truth,
            tower,
            detect_centers(model, photo, cropper, confidence, merge_radius),
        )
        for photo, truth, tower in tqdm(
            _sample_center_voting(samples, n, seed), desc="Fotos", unit="foto"
        )
    ]


def plot_center_voting_predictions(
    predictions, confidence, match_radius, *, title, n=None, seed=42
):
    """Muestra aciertos, falsos positivos y omisiones, con sus recuentos por foto."""
    from src.utils.points import match_points

    sample = _sample_center_voting(predictions, n, seed)
    columns = min(3, len(sample))
    rows = (len(sample) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(4.25 * columns, 3.65 * rows + 0.7),
        squeeze=False,
    )
    fig.subplots_adjust(
        left=0.035,
        right=0.965,
        bottom=0.025,
        top=1 - 1.2 / fig.get_figheight(),
        hspace=0.28,
        wspace=0.1,
    )
    fig.suptitle(
        title, fontsize=16, fontweight="bold", y=1 - 0.18 / fig.get_figheight()
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker=marker,
                linestyle="none",
                markerfacecolor="none",
                markeredgecolor=color,
                markeredgewidth=1.5,
                label=label,
            )
            for label, marker, color in _CENTER_VOTING_MARKERS
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1 - 0.55 / fig.get_figheight()),
        ncols=3,
        fontsize=9,
        frameon=False,
    )
    for ax in axes.flat:
        ax.axis("off")

    details = []
    for ax, (photo, truth, tower, detections) in zip(axes.flat, sample):
        points = detections.loc[
            detections["confidence"] >= np.float32(confidence), ["x", "y"]
        ].to_numpy()
        result = match_points(points, truth, match_radius)
        matched_points = np.zeros(len(points), dtype=bool)
        matched_truth = np.zeros(len(truth), dtype=bool)
        for predicted, annotated, _ in result["pairs"]:
            matched_points[predicted] = True
            matched_truth[annotated] = True

        with Image.open(photo) as source:
            image = source.convert("RGB")
            width, height = image.size
            image.thumbnail((850, 850))
        ax.imshow(image, extent=(-0.5, width - 0.5, height - 0.5, -0.5))
        groups = (
            points[matched_points],
            points[~matched_points],
            truth[~matched_truth],
        )
        for coords, (_, marker, color) in zip(groups, _CENTER_VOTING_MARKERS):
            kwargs = (
                {"facecolors": "none", "edgecolors": color}
                if marker == "o"
                else {"color": color}
            )
            ax.scatter(*coords.T, marker=marker, linewidths=1, s=19, **kwargs)
        ax.set(xlim=(-0.5, width - 0.5), ylim=(height - 0.5, -0.5))
        tp, fp, fn = (result[key] for key in ("tp", "fp", "fn"))
        ax.set_title(
            f"{tower} · {photo.name}\nVP {tp}   FP {fp}   FN {fn}",
            fontsize=8.5,
            color="#334155",
        )
        details.append(
            {"Foto": photo.name, "Torre": tower, "VP": tp, "FP": fp, "FN": fn}
        )

    plt.show()
    return pd.DataFrame(details)


def _add_center_voting_metrics(counts):
    tp, fp, fn = (counts[key] for key in ("VP", "FP", "FN"))
    return counts.assign(
        Precisión=(tp / (tp + fp)).fillna(0),
        Recall=(tp / (tp + fn)).fillna(0),
        F1=(2 * tp / (2 * tp + fp + fn)).fillna(0),
    )


def summarize_center_voting_predictions(groups):
    """Calcula las métricas a partir del total de aciertos y errores por grupo."""
    totals = {
        split: {"Fotos": len(details), **details[["VP", "FP", "FN"]].sum().to_dict()}
        for split, details in groups.items()
    }
    return _add_center_voting_metrics(pd.DataFrame.from_dict(totals, orient="index"))


def evaluate_center_voting_thresholds(predictions, thresholds, match_radius):
    """Evalúa varios umbrales sobre las detecciones fusionadas al mínimo."""
    from scipy.sparse.csgraph import maximum_bipartite_matching
    from scipy.spatial import cKDTree

    totals = np.zeros((len(thresholds), 3), dtype=int)
    for _, truth, _, detections in predictions:
        points = detections[["x", "y"]].to_numpy(dtype=float)
        scores = detections["confidence"].to_numpy(dtype=np.float32)
        adjacency = (
            cKDTree(truth)
            .sparse_distance_matrix(
                cKDTree(points),
                match_radius,
                output_type="coo_matrix",
            )
            .tocsr()
        )
        adjacency.data[:] = 1  # Conserva también los pares de distancia cero.
        photo_counts = {}
        for i, threshold in enumerate(thresholds):
            keep = scores >= np.float32(threshold)
            count = int(keep.sum())
            if count not in photo_counts:
                # El F1 solo necesita el máximo número de pares, no sus distancias.
                pairs = maximum_bipartite_matching(
                    adjacency[:, keep], perm_type="column"
                )
                tp = int(np.count_nonzero(pairs >= 0))
                photo_counts[count] = tp, count - tp, len(truth) - tp
            totals[i] += photo_counts[count]

    counts = pd.DataFrame(
        totals,
        columns=["VP", "FP", "FN"],
        index=pd.Index(thresholds, name="Confianza"),
    )
    return _add_center_voting_metrics(counts)


def plot_center_voting_thresholds(sweep):
    """Grafica las métricas y devuelve el umbral con mayor F1."""
    best_confidence = sweep["F1"].sort_index(ascending=False).idxmax()
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    _style_metric_axis(ax)
    for metric, color in (
        ("Precisión", "#2563eb"),
        ("Recall", "#b45309"),
        ("F1", "#0f766e"),
    ):
        ax.plot(sweep.index, sweep[metric], color=color, label=metric, linewidth=2)
    ax.axvline(best_confidence, color="#64748b", linestyle="--", linewidth=1)
    ax.scatter(
        best_confidence, sweep.at[best_confidence, "F1"], color="#0f766e", zorder=3
    )
    ax.set(
        xlabel="Confianza mínima",
        ylabel="Métrica",
        title="Sensibilidad al umbral de confianza",
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.legend(title=f"Mayor F1 con {best_confidence:.0%} de confianza", frameon=False)
    plt.show()
    return best_confidence


def plot_center_voting_heatmaps(
    model,
    cropper,
    samples,
    *,
    confidence=0.05,
    merge_radius=10,
    title="Mapas de calor",
    n=6,
    seed=42,
    alpha=0.65,
    sigma=6,
    cmap="jet",
):
    """Visualiza mapas de confianza de los centros predichos."""
    import torch
    from tqdm.auto import tqdm

    from src.models.center_detection.inference import detect_centers

    sample = _sample_center_voting(samples, n, seed)

    columns = min(3, len(sample))
    rows = (len(sample) + columns - 1) // columns

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(5 * columns, 4.5 * rows + 0.7),
        squeeze=False,
        layout="constrained",
    )

    fig.suptitle(title, fontsize=16, fontweight="bold")

    for ax in axes.flat:
        ax.axis("off")

    # Kernel gaussiano para representar cada centro.
    radius = int(np.ceil(3 * sigma))
    grid = np.arange(-radius, radius + 1)

    kernel = np.exp(-(grid[:, None] ** 2 + grid[None, :] ** 2) / (2 * sigma**2)).astype(
        np.float32
    )

    was_training = model.training
    model.eval()

    try:
        with torch.inference_mode():
            for ax, (photo, truth, tower) in zip(
                axes.flat, tqdm(sample, desc="Heatmaps", unit="foto")
            ):
                detections = detect_centers(
                    model, photo, cropper, confidence, merge_radius
                )

                with Image.open(photo) as source:
                    image = source.convert("RGB")
                    width, height = image.size
                    image.thumbnail((1000, 1000))

                w, h = image.size
                heatmap = np.zeros((h, w), dtype=np.float32)

                # Proyectar los centros sobre la imagen visualizada.
                for x, y, score in detections[["x", "y", "confidence"]].to_numpy():
                    x = int(round((x + 0.5) * w / width - 0.5))
                    y = int(round((y + 0.5) * h / height - 0.5))

                    if not (0 <= x < w and 0 <= y < h):
                        continue

                    x0 = max(0, x - radius)
                    x1 = min(w, x + radius + 1)
                    y0 = max(0, y - radius)
                    y1 = min(h, y + radius + 1)

                    patch = (
                        kernel[
                            y0 - y + radius : y1 - y + radius,
                            x0 - x + radius : x1 - x + radius,
                        ]
                        * score
                    )

                    # Conservar la mayor confianza en zonas superpuestas.
                    region = heatmap[y0:y1, x0:x1]
                    np.maximum(region, patch, out=region)

                ax.imshow(image)

                im = ax.imshow(
                    heatmap,
                    cmap=cmap,
                    alpha=alpha * heatmap,
                    vmin=0,
                    vmax=1,
                    interpolation="bilinear",
                )

                ax.set_title(
                    f"{tower} · {photo.name}\n"
                    f"{len(detections)} centros · "
                    f"Conf. máx. {heatmap.max():.1%}",
                    fontsize=9,
                    color="#334155",
                )

    finally:
        model.train(was_training)

    cbar = fig.colorbar(
        im,
        ax=axes.ravel().tolist(),
        shrink=0.75,
        pad=0.02,
    )
    cbar.set_label("Confianza")

    plt.show()
    return fig
