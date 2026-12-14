"""Figuras de apoyo para la fusión (matplotlib / plotly)."""
from __future__ import annotations

import numpy as np

STATUS_COLOR = {"ok": "#2ca02c", "no_hit": "#d62728"}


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
    for ax in axes.ravel():
        ax.axis("off")
    for ax, name in zip(axes.ravel(), shown):
        show_photo_points(index[name], hits[hits.image == name], ax=ax, title=name)
        g = gt[gt.image_name == name]
        ax.scatter(g.x, g.y, marker="+", s=60, color="cyan", label="anotado")
    if len(shown):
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
    """Traza plotly (Scatter3d) para sumar a una figura 3D de la torre. ``X`` debe
    estar en el marco de la nube mostrada (usar ``apply_frame`` si se transformó)."""
    import plotly.graph_objects as go

    X = np.atleast_2d(X)
    return go.Scatter3d(x=X[:, 0], y=X[:, 1], z=X[:, 2], mode="markers", name=name,
                        marker=dict(size=size, color=color, line=dict(width=1, color="black")))
