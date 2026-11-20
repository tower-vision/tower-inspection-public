"""Centros del detector por foto completa y soporte multivista de los daños 3D."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.spatial import cKDTree

from src.cropping import Cropper
from src.models.center_detection.center_voting_detector import CenterVotingDetector, _image_tensor

from . import geometry as fg


def load_detector(weights, device: str = "cpu") -> CenterVotingDetector:
    """Carga un checkpoint de center-voting (sin pasar por la fábrica, que pide YOLO y RF-DETR)."""
    model = CenterVotingDetector(weights=None, backbone_mode="layer4")
    if weights != "none":
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def _merge(votes: np.ndarray, scores: np.ndarray, radius: float) -> np.ndarray:
    """Fusión greedy: el voto de mayor confianza absorbe a sus vecinos a ``radius`` px."""
    tree, suppressed, keep = cKDTree(votes), np.zeros(len(votes), bool), []
    for i in np.argsort(-scores, kind="stable"):
        if not suppressed[i]:
            keep.append(i)
            suppressed[tree.query_ball_point(votes[i], radius)] = True
    return np.asarray(keep, int)


@torch.inference_mode()
def detect_centers(model, path, cropper: Cropper, confidence: float,
                   merge_radius: float = 12.0) -> pd.DataFrame:
    """Corre center-voting por ventanas y fusiona los votos en píxeles de la foto.

    La fusión se hace sobre la foto completa, así un daño visible en dos ventanas
    solapadas da un solo centro.
    """
    image = np.asarray(Image.open(path).convert("RGB"))
    height, width = image.shape[:2]
    device = next(model.parameters()).device
    model.eval()
    votes, scores = [], []
    for w in cropper.plan((height, width)).windows:
        crop = Image.fromarray(cropper.extract(image, w))
        logits, offsets = model(_image_tensor(crop, None).unsqueeze(0).to(device))
        s = logits[0, 0].float().sigmoid()
        rows, cols = torch.where(s >= confidence)
        local = model.stride * (torch.stack((cols, rows), 1) + offsets[0][:, rows, cols].T.float())
        local = local.cpu().numpy()
        inside = (local >= 0).all(1) & (local[:, 0] < w.width) & (local[:, 1] < w.height)
        votes.append(local[inside] + (w.x0, w.y0))
        scores.append(s[rows, cols].cpu().numpy()[inside])
    votes, scores = np.concatenate(votes), np.concatenate(scores)
    if not len(votes):
        return pd.DataFrame(columns=["x", "y", "confidence"])
    keep = _merge(votes, scores, merge_radius)
    return pd.DataFrame({"x": votes[keep, 0], "y": votes[keep, 1], "confidence": scores[keep]})


def visibility(model, cloud: np.ndarray, names, X: np.ndarray,
               downsample: int = 8, tol: float = 0.03) -> pd.DataFrame:
    """Matriz foto × daño: True si el daño cae en el encuadre y nada de la nube lo tapa.

    Por foto se arma un z-buffer de la nube a 1/``downsample`` de resolución; un daño
    es visible si su profundidad no supera la del z-buffer en más de ``tol`` (relativo).
    """
    X = np.atleast_2d(X)
    out = {}
    for name in names:
        image = model.find_image_with_name(name)
        cam = model.cameras[image.camera_id]
        R, t = fg.pose_cam_from_world(image)
        w, h = cam.width // downsample + 1, cam.height // downsample + 1

        def project(P):
            Pc = P @ R.T + t
            front = Pc[:, 2] > 1e-9
            uv = np.full((len(P), 2), -1.0)
            uv[front] = np.asarray(cam.img_from_cam(Pc[front]), float).reshape(-1, 2)
            uv = np.clip(np.nan_to_num(uv, nan=-1.0, posinf=-1.0, neginf=-1.0), -1.0, 1e7)
            ij = np.floor(uv / downsample).astype(int)
            ok = front &(uv[:, 0] >= 0) & (uv[:, 0] < cam.width) & (uv[:, 1] >= 0) & (uv[:, 1] < cam.height)
            return ij, Pc[:, 2], ok

        ij, z, ok = project(cloud)
        zbuf = np.full((h, w), np.inf)
        np.minimum.at(zbuf, (ij[ok, 1], ij[ok, 0]), z[ok])
        ij, z, ok = project(X)
        seen = np.zeros(len(X), bool)
        seen[ok] = z[ok] * (1 - tol) <= zbuf[ij[ok, 1], ij[ok, 0]]
        out[name] = seen
    return pd.DataFrame(out, index=pd.RangeIndex(len(X), name="grupo")).T


def multiview_support(hits: pd.DataFrame, damages: pd.DataFrame, labels: np.ndarray,
                      visible: pd.DataFrame) -> pd.DataFrame:
    """Agrega a cada daño 3D en cuántas fotos se ve y en cuántas lo detectó el modelo."""
    located = hits.dropna(subset=["X", "Y", "Z"]).reset_index(drop=True)
    detected = pd.crosstab(labels, located["image"]).reindex(columns=visible.index, fill_value=0) > 0
    damages = damages.copy()
    damages["fotos_visible"] = (visible | detected.T.values).sum(axis=0).to_numpy()
    damages["fotos_detectado"] = detected.sum(axis=1).to_numpy()
    damages["soporte"] = damages.fotos_detectado / damages.fotos_visible
    return damages


def cluster_hits(hits: pd.DataFrame, eps: float, score_col: str | None = None):
    """Agrupa impactos 3D con enlace simple a distancia ``eps`` y devuelve (daños, etiquetas)."""
    from scipy.cluster.hierarchy import fcluster, linkage

    h = hits.dropna(subset=["X", "Y", "Z"]).reset_index(drop=True)
    P = h[["X", "Y", "Z"]].to_numpy()
    labels = (fcluster(linkage(P, "single"), t=eps, criterion="distance") - 1
              if len(P) > 1 else np.zeros(len(P), int))
    rows = []
    for g in range(labels.max() + 1 if len(P) else 0):
        m = labels == g
        c = P[m].mean(axis=0)
        row = dict(grupo=g, n_puntos=int(m.sum()), X=c[0], Y=c[1], Z=c[2],
                   dispersion=float(np.linalg.norm(P[m] - c, axis=1).max()))
        if score_col:
            row["confianza_media"] = float(h.loc[m, score_col].mean())
        rows.append(row)
    return pd.DataFrame(rows), labels


def match_3d(pred: np.ndarray, gt: np.ndarray, radius: float) -> dict:
    """Asignación uno a uno por cercanía entre daños predichos y anotados en 3D."""
    from scipy.optimize import linear_sum_assignment

    pred, gt = np.atleast_2d(pred).reshape(-1, 3), np.atleast_2d(gt).reshape(-1, 3)
    tp = 0
    if len(pred) and len(gt):
        d = np.linalg.norm(pred[:, None] - gt[None], axis=2)
        r, c = linear_sum_assignment(np.where(d <= radius, d, 1e9))
        tp = int((d[r, c] <= radius).sum())
    fp, fn = len(pred) - tp, len(gt) - tp
    return dict(tp=tp, fp=fp, fn=fn, precision=tp / max(1, tp + fp),
                recall=tp / max(1, tp + fn), f1=2 * tp / max(1, 2 * tp + fp + fn))
