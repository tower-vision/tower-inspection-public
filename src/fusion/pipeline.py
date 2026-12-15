"""Pasos del notebook de fusión 2D → 3D, para que el notebook solo los llame."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import open3d as o3d
import pandas as pd
import pycolmap
from PIL import Image

from src.reconstruction.paths import t02_reconstruction
from src.reconstruction.sfm import tower_frame

from . import detections as fd
from . import geometry as fg

F_REF = (
    2741.0  # foco de la cámara gran angular: los radios en px se miden a esta escala
)


@dataclass
class Scene:
    """Reconstrucción de una torre: poses, nube limpia y fotos de detección con pose."""

    model: pycolmap.Reconstruction
    frame: np.ndarray  # marco de la torre, solo para dibujar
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
        return (
            o3d.geometry.PointCloud(self.tower)
            .voxel_down_sample(voxel)
            .transform(self.frame)
        )


def _index_original_photos(
    raw: Path, sparse: Path, names: list[str]
) -> dict[str, Path]:
    """Enlaza los nombres de COLMAP con las fotos originales de detección."""
    manifest = sparse.parent.parent / "images.json"
    sources = {}
    if manifest.is_file():
        entries = json.loads(manifest.read_text(encoding="utf-8"))["images"]
        sources = {row["name"]: Path(row["source"]) for row in entries}
    index = {}
    for name in names:
        source = sources.get(name)
        if source is not None and source.parent.name != "detection":
            continue
        path = raw / "detection" / (source.name if source is not None else name)
        if path.is_file():
            index[name] = path
    return index


def load_scene(raw: Path, recon: Path) -> Scene:
    paths = t02_reconstruction(raw, recon)
    cleaned = paths.surface / "cleaned.ply"
    for path in (paths.sparse, cleaned):
        if not path.exists():
            raise FileNotFoundError(
                f"Falta {path}. Prepará la reconstrucción de T02 según el README."
            )
    model = pycolmap.Reconstruction(paths.sparse)
    tower = o3d.io.read_point_cloud(str(cleaned))
    images = {model.images[i].name: model.images[i] for i in model.reg_image_ids()}
    index = _index_original_photos(raw, paths.sparse, sorted(images))
    return Scene(
        model=model,
        frame=tower_frame(model),
        tower=tower,
        cloud=np.asarray(tower.points),
        index=index,
        images=images,
        names=list(index),
    )


def load_or_detect(
    scene: Scene, weights: Path, out: Path, conf: float, merge_px: float, *, device: str = "cpu"
) -> pd.DataFrame:
    """Reutiliza centros cuando coinciden el checkpoint, las fotos y la configuración."""
    from src.cropping import Cropper

    if not scene.names:
        raise ValueError("La reconstrucción no tiene fotos de detección registradas.")
    cropper = Cropper()
    photos = []
    for name in sorted(scene.names):
        path = scene.index[name].resolve()
        stat = path.stat()
        photos.append((name, str(path), stat.st_size, stat.st_mtime_ns))
    with weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    settings = dict(
        weights=digest,
        confidence=conf,
        merge_px=merge_px,
        crop=asdict(cropper.config),
        photos=photos,
    )
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    csv = out / "cache" / f"detecciones_{key}.csv"
    if csv.is_file():
        return pd.read_csv(csv)

    # PyTorch y COLMAP pueden cargar runtimes OpenMP distintos en macOS.
    csv.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=csv.parent.resolve()) as temp:
        folder = Path(temp)
        manifest = folder / "photos.json"
        manifest.write_text(
            json.dumps({name: path for name, path, _, _ in photos}), encoding="utf-8"
        )
        pending = folder / "detections.csv"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.pipelines.center_detection.inference",
                "--photos",
                str(manifest),
                "--weights",
                str(weights.resolve()),
                "--output",
                str(pending),
                "--confidence",
                str(conf),
                "--merge-radius",
                str(merge_px),
                "--device",
                device,
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
        )
        pending.replace(csv)
    return pd.read_csv(csv)


def manual_centers(path: Path, scene: Scene, tower: str = "T02") -> pd.DataFrame:
    """Centros anotados en las fotos de la torre que tienen pose.

    Incluye las fotos revisadas y las que conservan propuestas de IA pendientes.
    """
    ann = pd.read_json(path, lines=True)
    ann = ann[(ann.tower_id == tower) & (ann.center_source == "manual")]
    names = {scene.index[name].name: name for name in scene.names}
    ann = ann.assign(name=ann.file_name.map(lambda f: names.get(Path(f).name)))
    return pd.DataFrame(
        [
            dict(image_name=r.name, x=x, y=y)
            for r in ann[ann.name.notna()].itertuples()
            for x, y in r.objects["center"]
        ],
        columns=["image_name", "x", "y"],
    )


def lift(scene: Scene, points: pd.DataFrame) -> pd.DataFrame:
    """Lleva cada centro 2D a la torre con la nube densa (radio escalado con el foco)."""
    extras = [column for column in points if column not in ("image_name", "x", "y")]
    if points.empty:
        return pd.DataFrame(columns=(*fg.DENSE_HIT_COLUMNS, "camera", *extras))
    out = []
    for name, grp in points.groupby("image_name"):
        with Image.open(scene.index[name]) as photo:
            photo_size = photo.size
        r = fg.locate_points_dense(
            scene.model,
            name,
            grp[["x", "y"]].to_numpy(),
            scene.cloud,
            photo_size=photo_size,
            radius_px=15 * scene.scale(name),
        )
        extra = {c: grp[c].to_numpy() for c in extras}
        out.append(r.assign(camera=scene.images[name].camera_id, **extra))
    return pd.concat(out, ignore_index=True)


def damages_3d(scene: Scene, hits: pd.DataFrame, eps: float, min_fotos: int):
    """Daños 3D (impactos a menos de ``eps``) con su soporte multivista; devuelve (daños, etiquetas)."""
    damages, labels = fd.cluster_hits(hits, eps, score_col="confidence")
    visible = fd.visibility(
        scene.model, scene.cloud, scene.names, damages[["X", "Y", "Z"]].to_numpy()
    )
    damages = fd.multiview_support(hits, damages, labels, visible)
    damages["confirmado"] = damages.fotos_detectado >= min_fotos
    return damages, labels


def plot_groups(
    scene: Scene, hits: pd.DataFrame, radius_px: float, eps: float, min_fotos: int
):
    """Puntos para dibujar: grupos de cada foto (a ``radius_px``) unidos en 3D a ``eps``.

    Solo visual. Devuelve (puntos, etiquetas): ``puntos`` trae ``n`` (detecciones que junta),
    las columnas de soporte multivista y ``confirmado``; ``etiquetas`` dice a qué punto va
    cada impacto ubicado (``hits`` sin los ``no_hit``, en orden).
    """
    located = hits.dropna(subset=["X", "Y", "Z"]).reset_index(drop=True)
    groups, rep_of = fd.group_detections(
        located, radius_px, {n: scene.scale(n) for n in scene.names}, members=True
    )
    points, group_labels = fd.cluster_hits(groups.reset_index(drop=True), eps)
    labels = rep_of.map(pd.Series(group_labels, index=groups.index)).to_numpy(int)
    points["n"] = np.bincount(labels, minlength=len(points))
    visible = fd.visibility(
        scene.model, scene.cloud, scene.names, points[["X", "Y", "Z"]].to_numpy()
    )
    points = fd.multiview_support(located, points, labels, visible)
    points["confirmado"] = points.fotos_detectado >= min_fotos
    print(
        f"{len(located)} impactos → {len(groups)} grupos en las fotos → {len(points)} puntos en el dibujo"
    )
    return points, labels


def compare_with_manual(
    hits: pd.DataFrame, gt_hits: pd.DataFrame, eps: float, min_fotos: int
) -> pd.DataFrame:
    """Daños 3D del modelo contra los de los centros anotados, en las mismas fotos."""
    gt_damages, _ = fd.cluster_hits(gt_hits, eps)
    sub = hits[hits.image.isin(set(gt_hits.image))].reset_index(drop=True)
    pred, labels = fd.cluster_hits(sub, eps, score_col="confidence")
    n_photos = sub.dropna(subset=["X"]).groupby(labels).image.nunique().to_numpy()
    P, G = (d[["X", "Y", "Z"]].to_numpy() for d in (pred, gt_damages))
    return pd.DataFrame(
        {
            "todos": fd.match_3d(P, G, eps),
            f"≥{min_fotos} fotos": fd.match_3d(P[n_photos >= min_fotos], G, eps),
        }
    ).T
