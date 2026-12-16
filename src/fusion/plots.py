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


def multiview_figure(cloud, frame, damages, rays, crops, azimuth: float = 0.0):
    """Figura de votación multivista: rayos de cada foto hasta su daño y recortes.

    ``cloud`` son puntos de la nube en el marco de la torre; ``damages`` es un dict
    etiqueta -> (punto 3D en el marco, confirmado); ``rays`` una lista de
    (etiqueta del daño, centro de cámara en el marco, texto); ``crops`` una lista
    de (imagen, título, confirmado) para los recortes, en orden.
    """
    import matplotlib.pyplot as plt

    a = np.radians(azimuth)
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    proj = lambda X: (np.atleast_2d(X) @ rot.T)[:, [0, 2]]  # noqa: E731
    blue, gray = "#1d5fa8", "#6b7280"

    fig = plt.figure(figsize=(14, 6.6))
    grid = fig.add_gridspec(2, 4, width_ratios=[1.35, 0.05, 1, 1], wspace=0.08, hspace=0.18)
    ax = fig.add_subplot(grid[:, 0])
    p = proj(cloud)
    ax.scatter(p[:, 0], p[:, 1], s=0.05, c="0.78", lw=0, rasterized=True)
    for label, center, text in rays:
        X, confirmed = damages[label]
        (x0, y0), (x1, y1) = proj(center)[0], proj(X)[0]
        style = dict(color=blue, lw=1.6) if confirmed else dict(color=gray, lw=1.3, ls="--")
        ax.plot([x0, x1], [y0, y1], **style)
        ax.plot(x0, y0, "^", ms=9, color=style["color"])
        if text:
            ax.annotate(text, (x0, y0), xytext=(0, 7), textcoords="offset points",
                        ha="center", color=style["color"], fontsize=11)
    for label, (X, confirmed) in damages.items():
        x, y = proj(X)[0]
        ax.plot(x, y, "o" if confirmed else "X", ms=11, mec="black",
                mfc="#d97706" if confirmed else "#9ca3af")
        ax.annotate(label, (x, y), xytext=(10, -4), textcoords="offset points",
                    fontsize=15, weight="bold", color="#111827" if confirmed else "#374151")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(a) rayos de cada detección sobre la nube limpia", fontsize=12)
    slots = [grid[0, 2], grid[0, 3], grid[1, 2], grid[1, 3]]
    for slot, (image, title, confirmed) in zip(slots, crops):
        cax = fig.add_subplot(slot)
        cax.imshow(image)
        h, w = np.asarray(image).shape[:2]
        circle = plt.Circle((w / 2, h / 2), w * 0.11, fill=False, lw=2.2,
                            color=blue if confirmed else gray, ls="-" if confirmed else "--")
        cax.add_patch(circle)
        cax.set_xticks([]); cax.set_yticks([])
        for spine in cax.spines.values():
            spine.set_color(blue if confirmed else gray); spine.set_linewidth(2)
        cax.set_title(title, fontsize=11)
    return fig
