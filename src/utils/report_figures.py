"""Figuras del informe que se generan corriendo los modelos entrenados."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import to_rgba
from matplotlib.patches import ConnectionPatch, Rectangle
from PIL import Image

from src.models.center_detection.center_voting_detector import _image_tensor
from src.models.center_detection.voting import decode_votes, merge_votes

VOTE_COLOR = "#f5b800"
MAP_COLOR = "#1d4ed8"


@torch.inference_mode()
def center_voting_maps(model, crop: Image.Image):
    """Corre Center Voting sobre un recorte y devuelve confianza y offsets por celda."""
    device = next(model.parameters()).device
    logits, offsets = model(_image_tensor(crop, None).unsqueeze(0).to(device))
    return logits[0, 0].float().sigmoid().cpu().numpy(), offsets[0].float().cpu().numpy()


def _votes(scores, offsets, stride, confidence):
    rows, cols = np.nonzero(scores >= confidence)
    cells = np.stack((cols, rows), axis=1).astype(float)
    votes = stride * (cells + offsets[:, rows, cols].T)
    return stride * (cells + 0.5), votes, scores[rows, cols]


def plot_center_voting_figure(
    model,
    photo: Path,
    crop_xy: tuple[int, int],
    view: tuple[int, int, int],
    *,
    confidence: float = 0.75,
    merge_radius: float = 17.0,
    crop_size: int = 1024,
    zoom_size: int = 120,
    out: Path | None = None,
):
    """Figura de Center Voting: recorte, mapa de confianza, votos de un daño y centros.

    crop_xy es la esquina del recorte de crop_size px que entra al modelo y view =
    (x, y, lado) la zona de la foto que se muestra. El detalle se centra en el centro
    detectado con más votos dentro de la vista.
    """
    with Image.open(photo) as source:
        image = source.convert("RGB")
    x0, y0 = crop_xy
    crop = image.crop((x0, y0, x0 + crop_size, y0 + crop_size))
    scores, offsets = center_voting_maps(model, crop)
    stride = model.stride

    cells, votes, vote_scores = _votes(scores, offsets, stride, confidence)
    kept = merge_votes(votes, vote_scores, merge_radius) if len(votes) else np.array([], int)
    centers = votes[kept]

    vx, vy, side = view[0] - x0, view[1] - y0, view[2]
    view_box = (vx, vx + side, vy + side, vy)  # extent de imshow en coordenadas del recorte

    def inside(points, box, margin=0):
        x, y = points[:, 0], points[:, 1]
        return (x >= box[0] - margin) & (x < box[1] + margin) & (y >= box[3] - margin) & (y < box[2] + margin)

    # El detalle va sobre el centro con más votos a menos del radio de fusión.
    half = zoom_size / 2
    safe = (view_box[0] + half, view_box[1] - half, view_box[2] - half, view_box[3] + half)
    visible = centers[inside(centers, safe)] if len(centers) else centers
    if not len(visible):
        raise ValueError("Ningún centro detectado cae dentro de la vista elegida.")
    support = [np.sum(np.hypot(*(votes - c).T) < merge_radius) for c in visible]
    focus = visible[int(np.argmax(support))]
    zoom_box = (focus[0] - half, focus[0] + half, focus[1] + half, focus[1] - half)

    view_img = np.asarray(crop)
    heat = np.kron(scores, np.ones((stride, stride)))
    rgba = np.zeros((*heat.shape, 4))
    rgba[..., :3] = to_rgba(MAP_COLOR)[:3]
    rgba[..., 3] = np.clip((heat - 0.2) / (confidence - 0.2), 0, 1) * 0.85

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), gridspec_kw=dict(wspace=0.12))
    for ax in axes:
        ax.imshow(view_img)
        ax.set_xticks([]), ax.set_yticks([])
    axes[1].imshow(rgba, extent=(0, crop_size, crop_size, 0))
    for ax in (axes[0], axes[1], axes[3]):
        ax.set_xlim(view_box[0], view_box[1]), ax.set_ylim(view_box[2], view_box[3])

    # Detalle: flechas de cada celda a su voto.
    ax = axes[2]
    ax.set_xlim(zoom_box[0], zoom_box[1]), ax.set_ylim(zoom_box[2], zoom_box[3])
    near = inside(cells, zoom_box) & inside(votes, zoom_box)
    for (cx, cy), (tx, ty) in zip(cells[near], votes[near]):
        ax.annotate("", (tx, ty), (cx, cy), arrowprops=dict(
            arrowstyle="-", color="0.15", lw=0.6, alpha=0.7))
    ax.scatter(*votes[near].T, s=14, c=VOTE_COLOR, edgecolors="0.2", linewidths=0.4, zorder=3)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    axes[1].add_patch(Rectangle((zoom_box[0], zoom_box[3]), zoom_size, zoom_size,
                                fill=False, ec="0.15", lw=1.2))
    for corner_a, corner_b in (((zoom_box[1], zoom_box[3]), (0, 1)), ((zoom_box[1], zoom_box[2]), (0, 0))):
        fig.add_artist(ConnectionPatch(corner_a, corner_b, "data", "axes fraction",
                                       axesA=axes[1], axesB=axes[2], ls=":", lw=1, color="0.15"))

    shown = centers[inside(centers, view_box)] if len(centers) else centers
    axes[3].scatter(*shown.T, s=110, facecolors="none", edgecolors=VOTE_COLOR, linewidths=2.4)
    axes[3].scatter(*shown.T, s=110, facecolors="none", edgecolors="0.15", linewidths=0.6)

    fig.patch.set_facecolor("white")
    if out is not None:
        fig.savefig(out, dpi=200, bbox_inches="tight", pad_inches=0.02)
    return fig, dict(centers=len(shown), focus_votes=int(max(support)))
