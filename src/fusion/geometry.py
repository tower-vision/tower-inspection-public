"""Geometría de la fusión 2D → 3D.

Convenciones (importante para no mezclar marcos):

* Todo se calcula en el **marco de COLMAP** (el de ``sparse/0``, ``fused.ply`` y
  ``mesh.ply``). ``viz.tower_frame`` solo se usa para visualizar: si se
  transforma la malla, hay que transformar también las poses, o mejor, lanzar
  los rayos en el marco original y transformar solo el resultado (``apply_frame``).
* Un punto 2D está en píxeles de la foto original, con origen en la esquina
  superior izquierda de la imagen (el centro del primer píxel es (0.5, 0.5)),
  que es la convención de COLMAP y la de las cajas normalizadas × (W, H).
* La escala del modelo es arbitraria hasta fijarla con ``scale_from_reference``.

Las funciones puras (``ray_from_pose``, ``consolidate_hits``) no dependen de
pycolmap ni de Open3D; el resto importa Open3D de forma perezosa.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Adaptadores de pycolmap (cambian entre versiones)
# --------------------------------------------------------------------------

def _call(x):
    return x() if callable(x) else x


def pose_cam_from_world(image) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (R, t) con ``x_cam = R @ x_world + t``."""
    try:
        m = np.asarray(_call(image.cam_from_world).matrix(), dtype=float)
        return m[:3, :3], m[:3, 3]
    except AttributeError:  # pycolmap antiguo
        return np.asarray(image.rotation_matrix(), float), np.asarray(image.tvec, float)


def camera_center(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return -R.T @ t


def _cam_from_img(cam, xy: np.ndarray) -> np.ndarray:
    """Coordenadas normalizadas (x/z, y/z), con la distorsión del modelo deshecha."""
    fn = getattr(cam, "cam_from_img", None) or cam.image_to_world
    out = []
    for p in np.atleast_2d(xy):
        r = fn(np.asarray(p, dtype=float))
        out.append(np.full(2, np.nan) if r is None else np.asarray(r, float).reshape(-1)[:2])
    return np.array(out)


def _point2d_has_3d(p) -> bool:
    h = getattr(p, "has_point3D", None)
    if callable(h):
        return bool(h())
    return p.point3D_id != 2**64 - 1


# --------------------------------------------------------------------------
# Tablas de inspección
# --------------------------------------------------------------------------

def camera_table(model) -> pd.DataFrame:
    """Una fila por cámara: modelo, tamaño, parámetros y cuántas fotos la usan."""
    uses = pd.Series([im.camera_id for im in model.images.values()]).value_counts()
    rows = []
    for cid, cam in model.cameras.items():
        rows.append(dict(
            camera_id=cid, modelo=cam.model_name, ancho=cam.width, alto=cam.height,
            foco_px=round(float(_call(cam.mean_focal_length)), 1),
            params=np.round(np.asarray(cam.params, float), 5).tolist(),
            fotos=int(uses.get(cid, 0)),
        ))
    return pd.DataFrame(rows).set_index("camera_id")


def image_table(model) -> pd.DataFrame:
    """Una fila por foto del modelo, con su cámara y si tiene pose."""
    rows = []
    for iid, im in model.images.items():
        rows.append(dict(image_id=iid, name=im.name, camera_id=im.camera_id,
                         registrada=bool(_call(im.has_pose)), puntos3d=int(_call(im.num_points3D))))
    return pd.DataFrame(rows).set_index("image_id")


# --------------------------------------------------------------------------
# Rayos
# --------------------------------------------------------------------------

def ray_from_pose(R: np.ndarray, t: np.ndarray, xy_norm: np.ndarray):
    """Rayos en el marco del mundo a partir de coordenadas normalizadas (x/z, y/z).

    Devuelve ``(origen[3], direcciones[N, 3])`` con direcciones unitarias.
    """
    xy_norm = np.atleast_2d(xy_norm).astype(float)
    d_cam = np.c_[xy_norm, np.ones(len(xy_norm))]
    d_cam /= np.linalg.norm(d_cam, axis=1, keepdims=True)
    return camera_center(R, t), d_cam @ R  # (R^T d) en filas


def scale_xy_to_camera(xy: np.ndarray, photo_size: tuple[int, int], cam) -> np.ndarray:
    """Lleva píxeles de la foto original al tamaño con que COLMAP registró la cámara.

    Si el pipeline redimensionó las fotos (p. ej. ``max_image_size``), los
    parámetros de la cámara están en ese tamaño y el punto debe escalarse igual.
    """
    W, H = photo_size
    sx, sy = cam.width / W, cam.height / H
    if abs(sx - sy) / max(sx, sy) > 0.01:
        raise ValueError(
            f"La relación de aspecto cambió: foto {W}x{H}, cámara {cam.width}x{cam.height}."
        )
    return np.atleast_2d(xy).astype(float) * np.array([sx, sy])


def pixel_to_ray(model, image, xy, photo_size: tuple[int, int] | None = None):
    """Rayo(s) del mundo para puntos 2D de ``image`` (objeto pycolmap)."""
    cam = model.cameras[image.camera_id]
    xy = np.atleast_2d(xy).astype(float)
    if photo_size is not None:
        xy = scale_xy_to_camera(xy, photo_size, cam)
    R, t = pose_cam_from_world(image)
    return ray_from_pose(R, t, _cam_from_img(cam, xy))


# --------------------------------------------------------------------------
# Raycast sobre la malla
# --------------------------------------------------------------------------

def build_scene(mesh):
    """RaycastingScene de Open3D a partir de una ``o3d.geometry.TriangleMesh``
    (en el MISMO marco que las poses)."""
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene


def cast_rays(scene, origins: np.ndarray, dirs: np.ndarray):
    """Devuelve ``t_hit`` (inf si no hay impacto) y la normal de la cara impactada."""
    import open3d as o3d

    dirs = np.atleast_2d(dirs)
    origins = np.broadcast_to(np.atleast_2d(origins), dirs.shape)
    rays = np.c_[origins, dirs].astype(np.float32)
    ans = scene.cast_rays(o3d.core.Tensor(rays))
    return ans["t_hit"].numpy().astype(float), ans["primitive_normals"].numpy().astype(float)


# --------------------------------------------------------------------------
# Control con la nube dispersa (camino A)
# --------------------------------------------------------------------------

def _image_sparse(model, image):
    """(xy2d[N,2], profundidad[N]) de las observaciones con punto 3D de la foto."""
    R, t = pose_cam_from_world(image)
    xy, z = [], []
    for p in image.points2D:
        if not _point2d_has_3d(p):
            continue
        X = np.asarray(model.points3D[p.point3D_id].xyz, float)
        xy.append(np.asarray(p.xy, float))
        z.append((R @ X + t)[2])
    return np.array(xy).reshape(-1, 2), np.array(z)


def locate_points(model, scene, image_name: str, xy, photo_size=None,
                  sparse_radius_px: float = 60.0, min_sparse: int = 3,
                  depth_tol: float = 0.15) -> pd.DataFrame:
    """Lanza un rayo por cada punto 2D y lo asocia a la malla.

    ``status``:
      * ``no_hit``     el rayo no toca la malla (fondo o hueco): no se asigna nada.
      * ``ok``         impacto compatible con la profundidad de la nube dispersa cercana.
      * ``check``      la nube dispersa cercana discrepa (otra barra, hueco rellenado…).
      * ``unverified`` hay impacto pero casi no hay puntos dispersos para contrastar.

    ``ok`` indica coherencia entre dos fuentes, no que el punto esté verificado.
    """
    image = model.find_image_with_name(image_name)
    if image is None:
        raise KeyError(f"'{image_name}' no está en el modelo (¿se renombró al preparar los datos?)")
    if not _call(image.has_pose):
        raise ValueError(f"'{image_name}' está en el modelo pero sin pose (no registrada)")

    xy = np.atleast_2d(xy).astype(float)
    cam = model.cameras[image.camera_id]
    xy_cam = scale_xy_to_camera(xy, photo_size, cam) if photo_size is not None else xy
    R, t = pose_cam_from_world(image)
    origin, dirs = ray_from_pose(R, t, _cam_from_img(cam, xy_cam))
    t_hit, normals = cast_rays(scene, origin, dirs)

    sp_xy, sp_z = _image_sparse(model, image)
    rows = []
    for i, (p_img, p_cam) in enumerate(zip(xy, xy_cam)):
        hit = np.isfinite(t_hit[i])
        X = origin + t_hit[i] * dirs[i] if hit else np.full(3, np.nan)
        depth = (R @ X + t)[2] if hit else np.nan
        near = (np.linalg.norm(sp_xy - p_cam, axis=1) <= sparse_radius_px) if len(sp_xy) else np.array([], bool)
        n_sp = int(near.sum())
        sp_depth = float(np.median(sp_z[near])) if n_sp else np.nan
        ratio = depth / sp_depth if (hit and n_sp) else np.nan
        if not hit:
            status = "no_hit"
        elif n_sp < min_sparse:
            status = "unverified"
        else:
            status = "ok" if abs(ratio - 1) <= depth_tol else "check"
        n = normals[i] if hit else np.full(3, np.nan)
        rows.append(dict(
            image=image_name, x=p_img[0], y=p_img[1], status=status,
            X=X[0], Y=X[1], Z=X[2], t_hit=t_hit[i], depth=depth,
            n_sparse=n_sp, sparse_depth=sp_depth, depth_ratio=ratio,
            cos_incidence=float(abs(n @ dirs[i])) if hit else np.nan,
        ))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Elevación con la nube densa MVS (alternativa a la malla)
# --------------------------------------------------------------------------

def locate_points_dense(model, image_name: str, xy, cloud, photo_size=None,
                        radius_px: float = 15.0, min_points: int = 5,
                        depth_band: float = 0.03, scene=None,
                        depth_tol: float = 0.15) -> pd.DataFrame:
    """Eleva puntos 2D a 3D con la nube densa, sin pasar por la malla.

    La nube (``cloud``, array N×3 en el marco de COLMAP) se proyecta en la foto.
    Para cada punto anotado se toman los puntos de la nube que caen a menos de
    ``radius_px`` (píxeles de la cámara del modelo) y se busca el grupo más
    cercano a la cámara con al menos ``min_points`` puntos dentro de una banda de
    profundidad ``depth_band`` (relativa). Esa exigencia descarta puntos sueltos
    delante de la superficie y las barras del fondo que se ven entre las del frente.
    La posición 3D es la del rayo del píxel a la profundidad mediana del grupo.

    ``status``:
      * ``no_hit``  no hay material medido a esa altura de la foto.
      * ``ok``      hay grupo; si se pasa ``scene`` (malla), además coincide con la
                    profundidad de la malla dentro de ``depth_tol``.
      * ``check``   solo con ``scene``: la malla discrepa de la nube densa.
    """
    image = model.find_image_with_name(image_name)
    if image is None:
        raise KeyError(f"'{image_name}' no está en el modelo")
    if not _call(image.has_pose):
        raise ValueError(f"'{image_name}' está en el modelo pero sin pose (no registrada)")

    xy = np.atleast_2d(xy).astype(float)
    cam = model.cameras[image.camera_id]
    xy_cam = scale_xy_to_camera(xy, photo_size, cam) if photo_size is not None else xy
    R, t = pose_cam_from_world(image)
    origin, dirs = ray_from_pose(R, t, _cam_from_img(cam, xy_cam))

    # Proyección de la nube a la foto (solo lo que está delante de la cámara).
    cloud = np.asarray(cloud, dtype=float)
    Xc = cloud @ R.T + t
    front = Xc[:, 2] > 1e-9
    Xc, Xw = Xc[front], cloud[front]
    uv = np.asarray(cam.img_from_cam(Xc), float).reshape(-1, 2)
    z = Xc[:, 2]

    t_mesh = cast_rays(scene, origin, dirs)[0] if scene is not None else None

    rows = []
    for i, (p_img, p_cam) in enumerate(zip(xy, xy_cam)):
        near = np.flatnonzero(np.hypot(uv[:, 0] - p_cam[0], uv[:, 1] - p_cam[1]) <= radius_px)
        group = None
        if len(near) >= min_points:
            order = near[np.argsort(z[near])]
            zs = z[order]
            j = np.searchsorted(zs, zs * (1 + depth_band), side="right")
            enough = np.flatnonzero(j - np.arange(len(zs)) >= min_points)
            if len(enough):
                k = enough[0]
                group = order[k:j[k]]
        if group is None:
            rows.append(dict(image=image_name, x=p_img[0], y=p_img[1], status="no_hit",
                             X=np.nan, Y=np.nan, Z=np.nan, t_hit=np.nan, depth=np.nan,
                             n_near=len(near), n_group=0, depth_spread=np.nan,
                             mesh_depth_ratio=np.nan))
            continue
        depth = float(np.median(z[group]))
        d_cam = np.r_[_cam_from_img(cam, p_cam[None, :])[0], 1.0]
        X_cam = d_cam / d_cam[2] * depth                      # punto del rayo con z = depth
        X = R.T @ (X_cam - t)
        ratio = np.nan
        status = "ok"
        if t_mesh is not None and np.isfinite(t_mesh[i]):
            ratio = float((R @ (origin + t_mesh[i] * dirs[i]) + t)[2] / depth)
            status = "ok" if abs(ratio - 1) <= depth_tol else "check"
        rows.append(dict(
            image=image_name, x=p_img[0], y=p_img[1], status=status,
            X=X[0], Y=X[1], Z=X[2], t_hit=float(np.linalg.norm(X - origin)), depth=depth,
            n_near=len(near), n_group=len(group),
            depth_spread=float((z[group].max() - z[group].min()) / depth),
            mesh_depth_ratio=ratio,
        ))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Reproyección y visibilidad en otras vistas
# --------------------------------------------------------------------------

def project_to_images(model, scene, X, eps_rel: float = 0.01, only_registered: bool = True) -> pd.DataFrame:
    """Proyecta un punto 3D en todas las fotos y comprueba oclusión por raycast.

    ``visible`` = cae dentro de la foto, delante de la cámara y nada de la malla
    se interpone entre la cámara y el punto (tolerancia ``eps_rel`` × distancia).
    Devuelve las filas ordenadas por distancia a la cámara.
    """
    X = np.asarray(X, float)
    recs, origins, dirs = [], [], []
    for iid, im in model.images.items():
        if only_registered and not _call(im.has_pose):
            continue
        cam = model.cameras[im.camera_id]
        R, t = pose_cam_from_world(im)
        Xc = R @ X + t
        C = camera_center(R, t)
        dist = float(np.linalg.norm(X - C))
        in_front = Xc[2] > 1e-9
        u = v = np.nan
        if in_front:
            uv = np.asarray(cam.img_from_cam(Xc[None, :]), float).reshape(-1)[:2]
            u, v = uv
        inside = bool(in_front and 0 <= u < cam.width and 0 <= v < cam.height)
        recs.append(dict(image_id=iid, name=im.name, u=u, v=v, distancia=dist,
                         en_frente=bool(in_front), dentro=inside, visible=False))
        origins.append(C)
        dirs.append((X - C) / max(dist, 1e-12))
    df = pd.DataFrame(recs)
    if df.empty:
        return df
    t_hit, _ = cast_rays(scene, np.array(origins), np.array(dirs))
    df["visible"] = df["dentro"].to_numpy() & (t_hit >= df["distancia"].to_numpy() * (1 - eps_rel))
    return df.sort_values("distancia").reset_index(drop=True)


# --------------------------------------------------------------------------
# Consolidación en defectos físicos
# --------------------------------------------------------------------------

def consolidate_hits(hits: pd.DataFrame, eps: float, score_col: str | None = None) -> pd.DataFrame:
    """Agrupa impactos 3D cercanos (enlace simple, distancia ``eps`` en unidades
    del modelo) y devuelve una fila por grupo.

    ``eps`` debe expresarse en unidades del modelo y elegirse con la escala y el
    ancho de las barras en mente: barras próximas no son la misma superficie, y
    el enlace simple puede encadenar puntos a lo largo de una barra.
    """
    from scipy.cluster.hierarchy import fcluster, linkage

    h = hits.dropna(subset=["X", "Y", "Z"]).reset_index(drop=True)
    if h.empty:
        return pd.DataFrame(columns=["grupo", "n_puntos", "n_fotos", "X", "Y", "Z", "dispersion"])
    P = h[["X", "Y", "Z"]].to_numpy()
    labels = fcluster(linkage(P, "single"), t=eps, criterion="distance") if len(P) > 1 else np.array([1])
    out = []
    for g in np.unique(labels):
        m = labels == g
        c = P[m].mean(axis=0)
        row = dict(grupo=int(g), n_puntos=int(m.sum()), n_fotos=int(h.loc[m, "image"].nunique()),
                   X=c[0], Y=c[1], Z=c[2], dispersion=float(np.linalg.norm(P[m] - c, axis=1).max()))
        if score_col:
            row["score_medio"] = float(h.loc[m, score_col].mean())
        out.append(row)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------
# Escala y marco de visualización
# --------------------------------------------------------------------------

def scale_from_reference(p_a, p_b, length_m: float) -> float:
    """Metros por unidad del modelo a partir de dos puntos 3D y su distancia real."""
    d = float(np.linalg.norm(np.asarray(p_a, float) - np.asarray(p_b, float)))
    if d == 0:
        raise ValueError("Los dos puntos de referencia coinciden")
    return length_m / d


def apply_frame(frame: np.ndarray, X) -> np.ndarray:
    """Aplica un 4×4 (p. ej. ``viz.tower_frame(model)``) a puntos (N,3) o (3,)."""
    X = np.atleast_2d(np.asarray(X, float))
    return (X @ np.asarray(frame)[:3, :3].T) + np.asarray(frame)[:3, 3]


# --------------------------------------------------------------------------
# Entradas de puntos
# --------------------------------------------------------------------------

def load_points_csv(path: str | Path) -> pd.DataFrame:
    """CSV con columnas ``image_name, x, y`` (píxeles originales) y opcionales
    ``width, height, score, note``."""
    df = pd.read_csv(path)
    missing = {"image_name", "x", "y"} - set(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas en {path}: {sorted(missing)}")
    return df


def centers_from_yolo_txt(txt_path: str | Path, width: int, height: int) -> pd.DataFrame:
    """Centros de cajas YOLO (``clase xc yc w h`` normalizado) en píxeles.

    PROVISIONAL: el centro de una caja puede caer fuera del daño; no es un
    punto interior revisado.
    """
    rows = []
    for line in Path(txt_path).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 5:
            _, xc, yc, w, h = map(float, parts[:5])
            rows.append(dict(x=xc * width, y=yc * height, w=w * width, h=h * height, provisional=True))
    return pd.DataFrame(rows, columns=["x", "y", "w", "h", "provisional"])


def find_photo(name: str, dirs: list[str | Path]) -> Path | None:
    """Busca la foto por nombre exacto o por nombre base dentro de ``dirs``."""
    for d in map(Path, dirs):
        if (d / name).is_file():
            return d / name
    base = Path(name).name
    for d in map(Path, dirs):
        hit = next(iter(d.rglob(base)), None) if d.exists() else None
        if hit is not None:
            return hit
    return None


def photo_index(dirs: list[str | Path]) -> dict[str, Path]:
    """Índice nombre-base → ruta para todas las fotos bajo ``dirs`` (una sola pasada).

    Si un nombre aparece en más de una carpeta se conserva el primero y se
    informa en ``photo_index.duplicates``.
    """
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    idx: dict[str, Path] = {}
    dup: list[str] = []
    for d in map(Path, dirs):
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if p.suffix.lower() in exts:
                if p.name in idx:
                    dup.append(p.name)
                else:
                    idx[p.name] = p
    photo_index.duplicates = dup
    return idx


def frame_check(model, scene, mesh, n_max: int = 5000, seed: int = 0) -> dict:
    """Comprueba que la malla y el modelo SfM están en el mismo marco.

    Toma puntos de la nube dispersa dentro de la caja de la malla y mide su
    distancia a la malla. Si el marco coincide, la mediana es pequeña frente
    al ancho de las barras; si no, es del orden del tamaño de la torre.
    """
    import open3d as o3d

    xyz = np.array([p.xyz for p in model.points3D.values()], float)
    bb = mesh.get_axis_aligned_bounding_box()
    lo, hi = np.asarray(bb.min_bound, float), np.asarray(bb.max_bound, float)
    inside = np.all((xyz >= lo) & (xyz <= hi), axis=1)
    cand = xyz[inside]
    if len(cand) == 0:
        return dict(n=0, mediana=np.nan, p90=np.nan, nota="ningún punto disperso cae en la caja de la malla: marcos distintos")
    rng = np.random.default_rng(seed)
    if len(cand) > n_max:
        cand = cand[rng.choice(len(cand), n_max, replace=False)]
    d = scene.compute_distance(o3d.core.Tensor(cand.astype(np.float32))).numpy()
    return dict(n=int(len(cand)), mediana=float(np.median(d)), p90=float(np.percentile(d, 90)), nota="")

