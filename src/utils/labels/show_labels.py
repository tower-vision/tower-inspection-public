"""Visualización de imágenes y sus anotaciones en metadata.jsonl."""

import json
from pathlib import Path, PurePosixPath

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

CLASS_NAMES = {0: "coating_loss", 1: "rust"}
CLASS_COLORS = {0: "deepskyblue", 1: "orangered"}


def show_labels(image_path, labels_path, *, figsize=(12, 9), show=True):
    """Grafica una imagen con todas sus cajas y clases del JSONL indicado.

    Args:
        image_path: Ruta a la imagen original.
        labels_path: Ruta al archivo maestro metadata.jsonl. Se recorren todos
            sus registros y se buscan los que tengan un ``file_name`` que
            coincida con la ruta de la imagen, incluyendo sus carpetas.
        figsize: Tamaño de la figura de Matplotlib en pulgadas.
        show: Si es True, llama a plt.show(). Usar False para guardar la figura
            o seguir editándola antes de mostrarla.

    Las cajas deben estar en formato [x_min, y_min, width, height], en píxeles,
    con sus clases en objects.categories. Si no hay registros para la imagen,
    las listas están vacías o el archivo de labels no existe, se muestra solo
    la imagen. Las rutas de imagen inválidas y los labels mal formados generan
    una excepción.

    Returns:
        El Axes de Matplotlib que contiene la imagen y las anotaciones.

    Example:
        >>> ax = show_labels(
        ...     "data/raw/T02/zoom/ejemplo.JPG",
        ...     "artifacts/labeling/v001/metadata.jsonl",
        ... )
    """
    image_path = Path(image_path).resolve()
    labels_path = Path(labels_path)
    annotations = []

    if labels_path.exists():
        with labels_path.open(encoding="utf-8") as labels_file:
            for line in labels_file:
                if not line.strip():
                    continue
                record = json.loads(line)
                relative_parts = PurePosixPath(record["file_name"]).parts
                # Comparar carpetas además del nombre evita mezclar torres.
                if (
                    not relative_parts
                    or image_path.parts[-len(relative_parts) :] != relative_parts
                ):
                    continue
                objects = record["objects"]
                annotations.extend(
                    zip(objects["bbox"], objects["categories"], strict=True)
                )

    # No aplicar rotación EXIF: las cajas usan la matriz original de píxeles.
    with Image.open(image_path) as image:
        pixels = image.convert("RGB")

    _, ax = plt.subplots(figsize=figsize)
    ax.imshow(pixels)
    for (x, y, width, height), class_id in annotations:
        color = CLASS_COLORS[class_id]
        ax.add_patch(
            Rectangle((x, y), width, height, fill=False, edgecolor=color, linewidth=2)
        )
        ax.annotate(
            f"{class_id}: {CLASS_NAMES[class_id]}",
            xy=(x, y),
            xytext=(0, 8),
            textcoords="offset points",
            color="white",
            fontsize=10,
            va="bottom",
            bbox={"facecolor": color, "edgecolor": "none", "alpha": 0.85, "pad": 2},
        )

    ax.set_title(image_path.name)
    ax.set_axis_off()
    ax.figure.tight_layout()
    if show:
        plt.show()
    return ax
