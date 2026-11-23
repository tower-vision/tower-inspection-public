"""Pasos del notebook de fusión 2D → 3D, para que el notebook solo los llame."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open3d as o3d
import pandas as pd
import pycolmap
from PIL import Image

from src.reconstruction.sfm import tower_frame

from . import detections as fd
from . import geometry as fg

F_REF = 2741.0          # foco de la cámara gran angular: los radios en px se miden a esta escala


@dataclass
class Scene:
    """Reconstrucción de una torre: poses, nube limpia y fotos de detección con pose."""
    model: pycolmap.Reconstruction
    frame: np.ndarray            # marco de la torre, solo para dibujar
    tower: o3d.geometry.PointCloud
    cloud: np.ndarray
    index: dict
    images: dict
    names: list

    def scale(self, name: str) -> float:
        """Cuánto más grande se ve la torre en esta foto que en la gran angular."""
        return self.model.cameras[self.images[name].camera_id].params[0] / F_REF

    def view(self, voxel: float = 0.02) -> o3d.geometry.PointCloud:
        """Nube submuestreada y en el marco de la torre, para los gráficos."""
        return o3d.geometry.PointCloud(self.tower).voxel_down_sample(voxel).transform(self.frame)


def load_scene(raw: Path, recon: Path) -> Scene:
    model = pycolmap.Reconstruction(recon / "T02_dense_all/sparse/0")
    tower = o3d.io.read_point_cloud(str(recon / "T02_tower_mesh/cleaned.ply"))
    images = {im.name: im for im in model.images.values()}
    return Scene(model=model, frame=tower_frame(model), tower=tower, cloud=np.asarray(tower.points),
                 index=fg.photo_index([raw / "detection", raw / "panoramic"]), images=images,
                 names=sorted(n for n in images if (raw / "detection" / n).exists()))


def load_or_detect(scene: Scene, weights: Path, out: Path, conf: float, merge_px: float) -> pd.DataFrame:
    """Centros del detector en todas las fotos; se guardan en un CSV para no repetir la inferencia."""
    csv = out / f"detecciones_{weights.parent.name}_c{conf}.csv"
    if csv.exists():
        return pd.read_csv(csv)
    if not weights.exists():
        raise FileNotFoundError(f"Faltan los pesos de center-voting: {weights}")
    from tqdm.auto import tqdm

    from src.cropping import Cropper

    detector, cropper = fd.load_detector(weights), Cropper()
    det = pd.concat([fd.detect_centers(detector, scene.index[n], cropper, conf, merge_px).assign(image_name=n)
                     for n in tqdm(scene.names)], ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    det.to_csv(csv, index=False)
    return det


def manual_centers(path: Path, scene: Scene, tower: str = "T02") -> pd.DataFrame:
    """Centros marcados a mano en las fotos de la torre que tienen pose."""
    ann = pd.read_json(path, lines=True)
    ann = ann[(ann.tower_id == tower) & (ann.center_source == "manual")]
    ann = ann.assign(name=ann.file_name.map(lambda f: Path(f).name))
    return pd.DataFrame([dict(image_name=r.name, x=x, y=y) for r in ann[ann.name.isin(scene.names)].itertuples()
                         for x, y in r.objects["center"]])


def lift(scene: Scene, points: pd.DataFrame) -> pd.DataFrame:
    """Lleva cada centro 2D a la torre con la nube densa (radio escalado con el foco)."""
    out = []
    for name, grp in points.groupby("image_name"):
        r = fg.locate_points_dense(scene.model, name, grp[["x", "y"]].to_numpy(), scene.cloud,
                                   photo_size=Image.open(scene.index[name]).size,
                                   radius_px=15 * scene.scale(name))
        extra = {c: grp[c].to_numpy() for c in grp.columns if c not in ("image_name", "x", "y")}
        out.append(r.assign(camera=scene.images[name].camera_id, **extra))
    return pd.concat(out, ignore_index=True)


def damages_3d(scene: Scene, hits: pd.DataFrame, eps: float, min_fotos: int):
    """Daños 3D (impactos a menos de ``eps``) con su soporte multivista; devuelve (daños, etiquetas)."""
    damages, labels = fd.cluster_hits(hits, eps, score_col="confidence")
    visible = fd.visibility(scene.model, scene.cloud, scene.names, damages[["X", "Y", "Z"]].to_numpy())
    damages = fd.multiview_support(hits, damages, labels, visible)
    damages["confirmado"] = damages.fotos_detectado >= min_fotos
    return damages, labels


def plot_groups(scene: Scene, hits: pd.DataFrame, radius_px: float, eps: float, min_fotos: int):
    """Puntos para dibujar: grupos de cada foto (a ``radius_px``) unidos en 3D a ``eps``.

    Solo visual. Devuelve (puntos, etiquetas): ``puntos`` trae ``n`` (detecciones que junta),
    las columnas de soporte multivista y ``confirmado``; ``etiquetas`` dice a qué punto va
    cada impacto ubicado (``hits`` sin los ``no_hit``, en orden), como pide el visor.
    """
    located = hits.dropna(subset=["X", "Y", "Z"]).reset_index(drop=True)
    groups, rep_of = fd.group_detections(located, radius_px, {n: scene.scale(n) for n in scene.names},
                                         members=True)
    points, group_labels = fd.cluster_hits(groups.reset_index(drop=True), eps)
    labels = rep_of.map(pd.Series(group_labels, index=groups.index)).to_numpy(int)
    points["n"] = np.bincount(labels, minlength=len(points))
    visible = fd.visibility(scene.model, scene.cloud, scene.names, points[["X", "Y", "Z"]].to_numpy())
    points = fd.multiview_support(located, points, labels, visible)
    points["confirmado"] = points.fotos_detectado >= min_fotos
    print(f"{len(located)} impactos → {len(groups)} grupos en las fotos → {len(points)} puntos en el dibujo")
    return points, labels


def compare_with_manual(hits: pd.DataFrame, gt_hits: pd.DataFrame, eps: float, min_fotos: int) -> pd.DataFrame:
    """Daños 3D del modelo contra los de los centros manuales, en las mismas fotos revisadas."""
    gt_damages, _ = fd.cluster_hits(gt_hits, eps)
    sub = hits[hits.image.isin(set(gt_hits.image))].reset_index(drop=True)
    pred, labels = fd.cluster_hits(sub, eps, score_col="confidence")
    n_photos = sub.dropna(subset=["X"]).groupby(labels).image.nunique().to_numpy()
    P, G = (d[["X", "Y", "Z"]].to_numpy() for d in (pred, gt_damages))
    return pd.DataFrame({
        "todos": fd.match_3d(P, G, eps),
        f"≥{min_fotos} fotos": fd.match_3d(P[n_photos >= min_fotos], G, eps),
    }).T
