"""Visor HTML autónomo de los daños 3D: clic en un daño → fotos donde se detectó.

Genera una carpeta con ``index.html``, ``data.js``, ``plotly.min.js`` y las imágenes.
Se abre con doble clic, sin servidor ni kernel, y funciona sin conexión.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import plotly
from PIL import Image, ImageDraw

from .geometry import apply_frame

_TEMPLATE = Path(__file__).with_name("viewer.html")


def _crop(img: Image.Image, x: float, y: float, half: int, size: int) -> Image.Image:
    """Recorte cuadrado alrededor de (x, y) con un círculo sobre la detección."""
    crop = img.crop((int(x) - half, int(y) - half, int(x) + half, int(y) + half)).resize((size, size))
    c, r = size / 2, 20
    ImageDraw.Draw(crop).ellipse((c - r, c - r, c + r, c + r), outline=(0, 255, 0), width=3)
    return crop


def export_viewer(out_dir, cloud_view, frame, damages: pd.DataFrame, located: pd.DataFrame,
                  labels: np.ndarray, index: dict, max_views: int = 6, half: int = 250,
                  crop_size: int = 320, thumb_width: int = 900, title: str = "Daños 3D") -> Path:
    """Escribe el visor en ``out_dir`` y devuelve la ruta de ``index.html``.

    ``cloud_view``: nube ya transformada al marco de dibujo (open3d, con colores).
    ``damages`` necesita ``grupo``, ``X``, ``Y``, ``Z``, ``confirmado``, ``fotos_detectado``
    y ``fotos_visible``; ``located`` son los impactos ubicados y ``labels`` su grupo.
    Por daño se guarda una vista por foto, hasta ``max_views`` de mayor confianza.
    """
    out = Path(out_dir)
    for sub in ("crops", "fotos"):
        shutil.rmtree(out / sub, ignore_errors=True)
        (out / sub).mkdir(parents=True)

    # Una vista por foto (la detección de mayor confianza) y hasta max_views por daño.
    hits = (located.assign(grupo=labels).sort_values("confidence", ascending=False)
            .drop_duplicates(["grupo", "image"]))
    hits = hits.groupby("grupo", group_keys=False).head(max_views).reset_index(drop=True)
    hits["crop"] = [f"crops/{i}.jpg" for i in range(len(hits))]

    photos = {}
    for name, grp in hits.groupby("image"):
        with Image.open(index[name]) as src:
            img = src.convert("RGB")
        for r in grp.itertuples():
            _crop(img, r.x, r.y, half, crop_size).save(out / r.crop, quality=80)
        thumb = img.copy()
        thumb.thumbnail((thumb_width, thumb_width))
        thumb.save(out / "fotos" / f"{Path(name).stem}.jpg", quality=75)
        photos[name] = dict(src=f"fotos/{Path(name).stem}.jpg", w=img.width, h=img.height)

    P = apply_frame(frame, damages[["X", "Y", "Z"]].to_numpy())
    views = {g: grp[["image", "x", "y", "confidence", "crop"]].round(3).to_dict("records")
             for g, grp in hits.groupby("grupo")}
    data = dict(
        title=title,
        cloud=dict(xyz=np.round(np.asarray(cloud_view.points), 4).tolist(),
                   rgb=(np.asarray(cloud_view.colors) * 255).astype(int).tolist()),
        damages=[dict(id=int(d.grupo), p=np.round(p, 4).tolist(), ok=bool(d.confirmado),
                      det=int(d.fotos_detectado), vis=int(d.fotos_visible),
                      views=views.get(d.grupo, []))
                 for d, p in zip(damages.itertuples(), P)],
        photos=photos,
    )
    (out / "data.js").write_text("window.DATA = " + json.dumps(data, ensure_ascii=False) + ";",
                                 encoding="utf-8")
    shutil.copy(Path(plotly.__file__).parent / "package_data/plotly.min.js", out)
    shutil.copy(_TEMPLATE, out / "index.html")
    return out / "index.html"
