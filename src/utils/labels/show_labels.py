"""Visualización de imágenes y sus anotaciones en metadata.jsonl."""

import json
from pathlib import Path, PurePosixPath

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

BOX_COLOR = "deepskyblue"


def show_labels(image_path, labels_path, figsize=(12, 9), show=True):
    """
    Grafica una imagen con todas sus cajas del inventario JSONL.

    Las cajas de objects.bbox usan [x_min, y_min, width, height] en píxeles. Si faltan
    labels, no hay coincidencias o las listas están vacías, muestra solo la imagen. Las
    imágenes inválidas y los labels mal formados generan una excepción.

    Args:
        image_path (Path | str): Ruta a la imagen original; se muestra sin aplicar
            rotación EXIF.
        labels_path (Path | str): Ruta al metadata.jsonl. Busca registros cuyo file_name
            coincida con el final de la ruta de imagen, incluidas sus carpetas.
        figsize (tuple[float, float]): Ancho y alto de la figura de Matplotlib, en
            pulgadas.
        show (bool): Si es True, llama a plt.show(); False permite guardar o editar la
            figura antes de mostrarla.

    Returns:
        matplotlib.axes.Axes: Ejes que contienen la imagen y sus anotaciones.

    Example:
        >>> ax = show_labels(
        ...     "data/raw/T02/detection/ejemplo.JPG",
        ...     "data/annotations/v001/metadata.jsonl",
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
                annotations.extend(objects["bbox"])

    # No aplicar rotación EXIF: las cajas usan la matriz original de píxeles.
    with Image.open(image_path) as image:
        pixels = image.convert("RGB")

    _, ax = plt.subplots(figsize=figsize)
    ax.imshow(pixels)
    for x, y, width, height in annotations:
        color = BOX_COLOR
        ax.add_patch(
            Rectangle((x, y), width, height, fill=False, edgecolor=color, linewidth=2)
        )
        ax.annotate(
            "Defecto",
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
