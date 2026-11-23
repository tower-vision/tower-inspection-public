"""Figuras de apoyo para la fusión (matplotlib / plotly)."""
from __future__ import annotations

import numpy as np

STATUS_COLOR = {"ok": "#2ca02c", "unverified": "#f2b01e", "check": "#e8751a", "no_hit": "#d62728"}


def show_photo_points(path, hits, ax=None, grid: int = 0, title: str | None = None):
    """Foto con los puntos 2D coloreados por ``status`` (o por defecto en azul)."""
    import matplotlib.pyplot as plt
    from PIL import Image

    img = Image.open(path)
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 7))
    ax.imshow(img)
    if grid:
        ax.set_xticks(np.arange(0, img.width, grid)); ax.set_yticks(np.arange(0, img.height, grid))
        ax.grid(color="w", alpha=0.35, lw=0.5); ax.tick_params(labelsize=6)
    for _, r in hits.iterrows():
        c = STATUS_COLOR.get(r.get("status", ""), "#1f77b4")
        ax.plot(r["x"], r["y"], "o", ms=9, mfc="none", mec=c, mew=2)
        if "status" in r:
            ax.annotate(r["status"], (r["x"], r["y"]), xytext=(8, -8), textcoords="offset points",
                        color=c, fontsize=8, weight="bold")
    ax.set_title(title or str(path).split("/")[-1], fontsize=10)
    if not grid:
        ax.axis("off")
    return ax


def photo_grid(index, hits, gt, n: int = 4):
    """Las ``n`` fotos con más centros ubicados, con lo detectado (por estado) y lo anotado."""
    import matplotlib.pyplot as plt

    shown = hits.groupby("image").status.apply(lambda s: (s == "ok").sum()).nlargest(n).index
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(14, 10))
    for ax, name in zip(axes.ravel(), shown):
        show_photo_points(index[name], hits[hits.image == name], ax=ax, title=name)
        g = gt[gt.image_name == name]
        ax.scatter(g.x, g.y, marker="+", s=60, color="cyan", label="anotado")
    axes.ravel()[0].legend(loc="lower right")
    fig.tight_layout()
    return fig


def damages_figure(view, frame, points, title: str = "Daños detectados sobre la nube de T02"):
    """Nube 3D con los puntos de ``plot_groups``: tamaño según cuántas detecciones junta cada uno."""
    from src.reconstruction import visualization as viz

    from .geometry import apply_frame

    fig = viz.plot_cloud_3d(view, title)
    for ok, color, label in ((True, "#2ca02c", "confirmado"), (False, "#e8751a", "una sola foto")):
        sel = points[points.confirmado == ok]
        fig.add_trace(hits_trace(apply_frame(frame, sel[["X", "Y", "Z"]].to_numpy()), name=label,
                                 color=color, size=(3 + 2 * np.log2(sel.n)).to_numpy()))
    return fig


def hits_trace(X, name="hits", color="#e8751a", size=5):
    """Traza plotly (Scatter3d) para sumar a ``viz.plot_mesh_3d``. ``X`` debe estar
    en el marco de la malla mostrada (usar ``apply_frame`` si se transformó)."""
    import plotly.graph_objects as go

    X = np.atleast_2d(X)
    return go.Scatter3d(x=X[:, 0], y=X[:, 1], z=X[:, 2], mode="markers", name=name,
                        marker=dict(size=size, color=color, line=dict(width=1, color="black")))


def camera_trace(centers, name="cámaras", color="#1f77b4", size=3):
    import plotly.graph_objects as go

    C = np.atleast_2d(centers)
    return go.Scatter3d(x=C[:, 0], y=C[:, 1], z=C[:, 2], mode="markers", name=name,
                        marker=dict(size=size, color=color))


def crop_views(rows, model, index, half: int = 150, ncols: int = 4, ref=None):
    """Mosaico de recortes alrededor de la reproyección de un punto 3D en varias vistas.

    ``rows``: filas de ``project_to_images`` (name, u, v en píxeles de cámara).
    ``index``: salida de ``photo_index``. Se escala de la cámara a la foto real.
    """
    import matplotlib.pyplot as plt
    from PIL import Image

    rows = list(rows.itertuples()) if hasattr(rows, "itertuples") else list(rows)
    n = len(rows)
    nrows = max(1, int(np.ceil(n / ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.2 * nrows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, r in zip(axes.ravel(), rows):
        path = index.get(r.name)
        if path is None:
            ax.set_title(f"{r.name}\n(foto no encontrada)", fontsize=7)
            continue
        img = Image.open(path)
        cam = model.cameras[model.find_image_with_name(r.name).camera_id]
        u, v = r.u * img.width / cam.width, r.v * img.height / cam.height
        box = (int(u - half), int(v - half), int(u + half), int(v + half))
        ax.imshow(img.crop(box), extent=(0, 2 * half, 2 * half, 0))
        ax.plot(half, half, "+", color="#e8751a", ms=14, mew=2)
        ax.set_title(f"{r.name}\n{r.distancia:.2f} u", fontsize=7)
    fig.tight_layout()
    return fig
