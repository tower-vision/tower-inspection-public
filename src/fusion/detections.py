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


def group_detections(points: pd.DataFrame, radius_px: float, scale: dict | None = None,
                     members: bool = False):
    """Junta, foto por foto, las detecciones a menos de ``radius_px`` entre sí.

    Dos detecciones quedan en el mismo grupo si hay una cadena de vecinas a menos del
    radio. Cada grupo se representa con la detección más cercana a su promedio (así cae
    sobre la estructura, no en el aire entre dos barras) y suma la columna ``n_grupo``.
    ``points`` necesita ``image``, ``x``, ``y``; ``scale`` (foto → factor) agranda el radio
    en las cámaras de mayor foco, para que mida lo mismo sobre la torre. Con ``members``
    devuelve además, para cada fila de ``points``, el índice de su representante.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    keep, sizes, rep_of = [], [], pd.Series(index=points.index, dtype=points.index.dtype)
    for name, grp in points.groupby("image"):
        xy = grp[["x", "y"]].to_numpy()
        r = radius_px * (scale or {}).get(name, 1.0)
        pairs = cKDTree(xy).query_pairs(r, output_type="ndarray")
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(xy),) * 2)
        _, comp = connected_components(graph, directed=False)
        for c in np.unique(comp):
            idx = np.flatnonzero(comp == c)
            center = xy[idx].mean(axis=0)
            rep = grp.index[idx[np.argmin(np.linalg.norm(xy[idx] - center, axis=1))]]
            keep.append(rep)
            sizes.append(len(idx))
            rep_of[grp.index[idx]] = rep
    reps = points.loc[keep].assign(n_grupo=sizes)
    return (reps, rep_of) if members else reps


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
                      visible: pd.DataFrame, reprojected: pd.DataFrame | None = None) -> pd.DataFrame:
    """Agrega a cada daño 3D en cuántas fotos se ve y en cuántas lo detectó el modelo.

    Sin ``reprojected`` cuenta las fotos cuyos centros cayeron en el grupo 3D; con la
    salida de :func:`reprojection_support` suma además las fotos con una detección
    cerca de la proyección del daño.
    """
    located = hits.dropna(subset=["X", "Y", "Z"]).reset_index(drop=True)
    detected = (pd.crosstab(labels, located["image"]).reindex(columns=visible.index, fill_value=0) > 0).T
    if reprojected is not None:
        detected = detected | reprojected.reindex(index=visible.index, fill_value=False).to_numpy()
    damages = damages.copy()
    damages["fotos_visible"] = (visible | detected.values).sum(axis=0).to_numpy()
    damages["fotos_detectado"] = detected.sum(axis=0).to_numpy()
    damages["soporte"] = damages.fotos_detectado / damages.fotos_visible
    return damages


def reprojection_support(model, X: np.ndarray, visible: pd.DataFrame, det: pd.DataFrame,
                         radius_px: float, f_ref: float = 2741.0) -> pd.DataFrame:
    """Matriz foto × daño: True si hay una detección cerca de donde el daño cae en la foto.

    Cada daño 3D se proyecta en las fotos donde es visible y se busca un centro de
    ``det`` (columnas image_name, x, y) a menos de ``radius_px``, escalado con el foco
    de cada cámara. Compara en píxeles, así no depende de que la profundidad de cada
    foto ubique el daño en el mismo punto 3D.
    """
    X = np.atleast_2d(X)
    by_photo = dict(tuple(det.groupby("image_name")))
    out = {}
    for name in visible.index:
        hit = np.zeros(len(X), bool)
        d = by_photo.get(name)
        if d is not None and len(d):
            image = model.find_image_with_name(name)
            cam = model.cameras[image.camera_id]
            R, t = fg.pose_cam_from_world(image)
            Pc = X @ R.T + t
            front = Pc[:, 2] > 1e-9
            uv = np.full((len(X), 2), -1e9)
            uv[front] = np.asarray(cam.img_from_cam(Pc[front]), float).reshape(-1, 2)
            dist, _ = cKDTree(d[["x", "y"]].to_numpy()).query(np.nan_to_num(uv, nan=-1e9))
            hit = dist <= radius_px * cam.params[0] / f_ref
        out[name] = hit & visible.loc[name].to_numpy()
    return pd.DataFrame(out, index=pd.RangeIndex(len(X), name="grupo")).T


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
            row["confianza_max"] = float(h.loc[m, score_col].max())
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
