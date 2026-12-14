"""Análisis exploratorio de las fotos crudas de las torres (sin anotaciones)."""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

KIND = {"detection": "detección", "panoramic": "panorámica"}
COLORS = {"detección": "#4c9be8", "panorámica": "#f2a65a"}
_XMP = re.compile(rb'drone-dji:(RelativeAltitude|GimbalPitchDegree)="([^"]+)"')


def describe_image(path: Path) -> dict:
    """
    Lee los metadatos de una foto y su brillo medio.

    De las fotos JPG toma cámara, fecha, focal equivalente e ISO del EXIF, y la
    altura sobre el despegue y la inclinación de la cámara del XMP de DJI. Las
    capturas PNG no tienen metadatos y esos campos quedan vacíos.

    Args:
        path (Path): Imagen dentro de ``<torre>/<detection|panoramic>/``.

    Returns:
        dict: Una fila con torre, tipo, formato, metadatos de captura y brillo
            medio en niveles de gris (0–255).
    """
    with Image.open(path) as image:
        exif = image.getexif()
        sub = exif.get_ifd(0x8769)
        with path.open("rb") as stream:
            xmp = dict(_XMP.findall(stream.read(150_000)))
        size = f"{image.width}×{image.height}"
        image.draft("L", (image.width // 8, image.height // 8))
        brightness = float(np.asarray(image.convert("L")).mean())
    return {
        "torre": path.parts[-3],
        "tipo": KIND[path.parts[-2]],
        "formato": path.suffix.lower()[1:],
        "cámara": exif.get(272),
        "fecha y hora": pd.to_datetime(exif.get(306), format="%Y:%m:%d %H:%M:%S", errors="coerce"),
        "resolución": size,
        "focal 35 mm": sub.get(41989),
        "ISO": sub.get(34855),
        "altura (m)": float(xmp.get(b"RelativeAltitude", "nan")),
        "inclinación (°)": float(xmp.get(b"GimbalPitchDegree", "nan")),
        "brillo": brightness,
    }


def load_images(raw: Path) -> pd.DataFrame:
    """
    Describe todas las imágenes JPG y PNG de ``raw/T*/{detection,panoramic}``.

    Args:
        raw (Path): Carpeta con una subcarpeta por torre.

    Returns:
        pd.DataFrame: Una fila por imagen, con las columnas de ``describe_image``.
    """
    paths = sorted(p for kind in KIND for p in Path(raw).glob(f"T*/{kind}/*")
                   if p.suffix.lower() in {".jpg", ".png"})
    return pd.DataFrame(describe_image(p) for p in paths)


def tower_inventory(images: pd.DataFrame, split_towers: dict) -> pd.DataFrame:
    """
    Resume por torre la partición, el vuelo, la cantidad de fotos y las cámaras.

    Args:
        images (pd.DataFrame): Salida de ``load_images``.
        split_towers (dict): Partición → lista de torres; las demás se marcan
            como excluidas.

    Returns:
        pd.DataFrame: Una fila por torre.
    """
    split_of = {tower: split for split, towers in split_towers.items() for tower in towers}
    rows = {}
    for tower, group in images.groupby("torre"):
        jpg = group[group["formato"] == "jpg"]
        times = jpg["fecha y hora"]
        rows[tower] = {
            "partición": split_of.get(tower, "excluida"),
            "fecha": times.min().date(),
            "horario": f"{times.min():%H:%M}–{times.max():%H:%M}",
            "detección": int((group["tipo"] == "detección").sum()),
            "panorámicas": int((group["tipo"] == "panorámica").sum()),
            "capturas PNG": int((group["formato"] == "png").sum()),
            "cámaras": ", ".join(sorted(jpg["cámara"].dropna().unique())),
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("torre")


def camera_table(images: pd.DataFrame) -> pd.DataFrame:
    """Cuenta las fotos JPG por cámara y focal equivalente en cada torre."""
    photos = images[images["formato"] == "jpg"]
    return pd.crosstab([photos["cámara"], photos["focal 35 mm"]], photos["torre"],
                       margins=True, margins_name="total")


def resolution_table(images: pd.DataFrame) -> pd.DataFrame:
    """Cuenta las imágenes por resolución en cada torre."""
    return pd.crosstab(images["resolución"], images["torre"])


def plot_examples(raw: Path, towers: list[str]):
    """
    Muestra una foto de detección y una panorámica de cada torre.

    Toma la foto JPG del medio de cada carpeta, ordenada por nombre.

    Args:
        raw (Path): Carpeta con una subcarpeta por torre.
        towers (list[str]): Torres en el orden de las columnas.

    Returns:
        matplotlib.figure.Figure: Grilla de 2 filas (detección, panorámica).
    """
    fig, axes = plt.subplots(2, len(towers), figsize=(3.2 * len(towers), 5.2), squeeze=False)
    for col, tower in enumerate(towers):
        for row, kind in enumerate(KIND):
            ax = axes[row, col]
            ax.axis("off")
            files = sorted((Path(raw) / tower / kind).glob("*.JPG"))
            if not files:
                ax.text(0.5, 0.5, f"sin {KIND[kind]}s", ha="center", va="center", color="gray")
                continue
            with Image.open(files[len(files) // 2]) as image:
                image.draft("RGB", (800, 600))
                ax.imshow(image.convert("RGB"))
            ax.set_title(f"{tower} · {KIND[kind]}", fontsize=10)
    fig.tight_layout()
    return fig


def plot_capture_conditions(images: pd.DataFrame, towers: list[str]):
    """
    Compara altura del dron, inclinación de la cámara y brillo por torre y tipo.

    La altura y la inclinación salen de los metadatos de las fotos JPG; el brillo
    incluye también las capturas PNG.

    Args:
        images (pd.DataFrame): Salida de ``load_images``.
        towers (list[str]): Torres en el orden del eje x.

    Returns:
        matplotlib.figure.Figure: Tres diagramas de caja.
    """
    photos = images[images["formato"] == "jpg"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for ax, column, data in [
        (axes[0], "altura (m)", photos),
        (axes[1], "inclinación (°)", photos),
        (axes[2], "brillo", images),
    ]:
        groups, values = [], []
        for tower in towers:
            for kind in KIND.values():
                value = data.loc[(data["torre"] == tower) & (data["tipo"] == kind), column].dropna()
                if len(value):
                    groups.append((tower, kind))
                    values.append(value)
        box = ax.boxplot(values, patch_artist=True, widths=0.6)
        for patch, (_, kind) in zip(box["boxes"], groups):
            patch.set_facecolor(COLORS[kind])
        ax.set_xticks(range(1, len(groups) + 1), [tower for tower, _ in groups])
        ax.set_title(column)
    axes[2].set_ylabel("nivel de gris medio (0–255)")
    axes[0].legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS.values()],
                   list(COLORS), frameon=False)
    fig.tight_layout()
    return fig
