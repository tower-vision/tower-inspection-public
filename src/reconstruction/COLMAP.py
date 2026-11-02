"""
COLMAP.py — Reconstrucción 3D de la torre T02 a partir de panorámicas equirectangulares.

Flujo completo (todo en Python, CPU, sin GPU NVIDIA):

    1. Convertir cada panorámica equirectangular (equirect 2:1) en VARIAS vistas
       perspectivas virtuales (pinhole). COLMAP/pycolmap asumen cámara perspectiva,
       por eso este paso es OBLIGATORIO: no se puede meter la equirectangular directo.
       Además leemos el GPS del EXIF de cada panorama para usarlo como prior de
       posición (todas las vistas de un panorama comparten el centro del panorama).
    2. Structure-from-Motion (SfM) disperso con pycolmap:
          extract_features  ->  matching  ->  incremental_mapping
       - Intrínsecos PINHOLE CONOCIDOS y FIJOS (los calculamos al renderizar).
       - Features SIFT reforzados (más puntos + affine shape) para la estructura
         reticulada repetitiva de la torre.
       - Priors de posición por GPS escritos en la base.
    3. Exportar la nube dispersa a .ply + resumen.

Por qué estas mejoras (la reconstrucción con --matcher sequential daba una nube
rala y fragmentada):
  * El dron sube por la torre sacando panoramas 360° a distintas alturas => hay
    grandes saltos de punto de vista entre panoramas. Para que el SfM no se parta
    hace falta MUESTREO DENSO (bajar TODAS las panoramas, no 1 de cada N).
  * El matching 'sequential' depende del orden de nombres, que al partir cada
    panorama en N vistas ya no sigue el recorrido => poco solape. Se reemplaza por
    'spatial' (empareja por cercanía usando el GPS; escalable a miles de vistas) o
    'exhaustive' (todas contra todas; robusto pero solo viable con pocas panoramas).

NO hay paso denso (MVS): requiere CUDA y acá no hay GPU NVIDIA. El entregable es la
nube DISPERSA + las poses de cámara.

Requisitos (en el .venv): pycolmap (4.x), opencv (cv2), numpy, Pillow (PIL).

Uso:
    # Test rápido (pocas panoramas, exhaustivo):
    python src/reconstruction/COLMAP.py --max-panos 20 --matcher exhaustive --out-size 1024

    # Corrida completa recomendada (todas las panoramas, spatial + GPS):
    python src/reconstruction/COLMAP.py --matcher spatial --out-size 1280

Abrí el resultado (artifacts/colmap_T02/sparse/points.ply) en MeshLab o CloudCompare.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

try:
    import pycolmap
except ImportError:  # pragma: no cover
    sys.exit("Falta pycolmap en el entorno. Activá el .venv e instalá pycolmap.")

try:
    from PIL import Image as PILImage
except ImportError:  # pragma: no cover
    PILImage = None


# --------------------------------------------------------------------------- #
# Rutas por defecto. Buscamos la raíz del repo subiendo carpetas hasta encontrar
# la que contiene "data/raw/T02/panoramic", así funciona sin importar dónde esté
# ubicado este archivo (p. ej. en src/reconstruction/).
# --------------------------------------------------------------------------- #
def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for base in [here.parent, *here.parents]:
        if (base / "data" / "raw" / "T02" / "panoramic").is_dir():
            return base
    return here.parent


REPO = _find_repo_root()
DEFAULT_INPUT = REPO / "data" / "raw" / "T02" / "panoramic"
DEFAULT_WORKDIR = REPO / "artifacts" / "colmap_T02"
EARTH_R = 6378137.0  # radio terrestre (m), para convertir GPS a metros locales


# --------------------------------------------------------------------------- #
# GPS: leer el EXIF del panorama y convertir lat/lon/alt a metros locales (ENU).
# --------------------------------------------------------------------------- #
def _dms_to_deg(dms, ref) -> float:
    """Convierte (grados, min, seg) + referencia (N/S/E/W) a grados decimales."""
    d, m, s = (float(x) for x in dms)
    val = d + m / 60.0 + s / 3600.0
    if ref in ("S", "W"):
        val = -val
    return val


def read_gps(path: Path):
    """Devuelve (lat, lon, alt) en grados/metros desde el EXIF, o None si no hay."""
    if PILImage is None:
        return None
    try:
        exif = PILImage.open(path)._getexif() or {}
    except Exception:
        return None
    gps = exif.get(34853)  # tag GPSInfo
    if not gps or 2 not in gps or 4 not in gps:
        return None
    lat = _dms_to_deg(gps[2], gps.get(1, "N"))
    lon = _dms_to_deg(gps[4], gps.get(3, "E"))
    alt = float(gps.get(6, 0.0))
    if gps.get(5, 0) == 1:  # altitud bajo el nivel del mar
        alt = -alt
    return lat, lon, alt


def gps_to_local_enu(coords: dict[str, tuple]) -> dict[str, list]:
    """Pasa {stem: (lat,lon,alt)} a {stem: [este, norte, arriba]} en metros.

    Usa una aproximación plana (equirectangular) centrada en el promedio del
    sitio: exacta a nivel centimétrico en un área de pocas hectáreas como ésta.
    """
    if not coords:
        return {}
    lats = np.array([c[0] for c in coords.values()])
    lons = np.array([c[1] for c in coords.values()])
    alts = np.array([c[2] for c in coords.values()])
    lat0, lon0, alt0 = lats.mean(), lons.mean(), alts.mean()
    cos0 = math.cos(math.radians(lat0))
    enu = {}
    for stem, (lat, lon, alt) in coords.items():
        e = math.radians(lon - lon0) * EARTH_R * cos0
        n = math.radians(lat - lat0) * EARTH_R
        u = alt - alt0
        enu[stem] = [e, n, u]
    return enu


# --------------------------------------------------------------------------- #
# PASO 1 — Conversión equirectangular -> vistas perspectivas (pinhole)
# --------------------------------------------------------------------------- #
def _rotation_yaw_pitch(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Rotación mundo<-cámara (yaw sobre eje Y vertical, pitch sobre eje X)."""
    yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
    r_yaw = np.array([[math.cos(yaw), 0.0, math.sin(yaw)],
                      [0.0, 1.0, 0.0],
                      [-math.sin(yaw), 0.0, math.cos(yaw)]])
    r_pitch = np.array([[1.0, 0.0, 0.0],
                        [0.0, math.cos(pitch), -math.sin(pitch)],
                        [0.0, math.sin(pitch), math.cos(pitch)]])
    return r_yaw @ r_pitch


def _build_remap(equi_w, equi_h, out_size, fov_deg, yaw_deg, pitch_deg):
    """Mapas (map_x, map_y) para cv2.remap de una vista virtual + focal en px."""
    f = (out_size / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    cx = cy = out_size / 2.0
    j, i = np.meshgrid(np.arange(out_size), np.arange(out_size), indexing="ij")
    xc, yc, zc = (i - cx) / f, (j - cy) / f, np.ones((out_size, out_size))
    dirs = np.stack([xc, -yc, zc], axis=-1)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    world = dirs @ _rotation_yaw_pitch(yaw_deg, pitch_deg).T
    xw, yw, zw = world[..., 0], world[..., 1], world[..., 2]
    lon = np.arctan2(xw, zw)
    lat = np.arcsin(np.clip(yw, -1.0, 1.0))
    map_x = (lon / (2.0 * math.pi) + 0.5) * equi_w
    map_y = (0.5 - lat / math.pi) * equi_h
    return map_x.astype(np.float32), map_y.astype(np.float32), f


def view_angles(yaw_steps: int, up_ring: bool, up_pitch: float) -> list[tuple[float, float]]:
    """Direcciones (yaw, pitch) por panorama.

    Anillo horizontal de ``yaw_steps`` vistas (solape generoso) + opcionalmente un
    anillo inclinado hacia arriba para captar la parte alta de la torre.
    """
    yaws = [i * 360.0 / yaw_steps for i in range(yaw_steps)]
    angles = [(y, 0.0) for y in yaws]
    if up_ring:
        angles += [(y, up_pitch) for y in yaws]
    return angles


def convert_panoramas(input_dir: Path, images_dir: Path, *, out_size, fov_deg,
                      max_panos, angles) -> tuple[float, dict]:
    """Convierte las equirectangulares en vistas pinhole. Devuelve (focal_px, gps).

    ``gps`` = {stem: (lat,lon,alt)} para los panoramas que tenían GPS en el EXIF.
    """
    panos = sorted(set(list(input_dir.glob("*.JPG")) + list(input_dir.glob("*.jpg"))))
    if not panos:
        sys.exit(f"No encontré imágenes .JPG en {input_dir}")
    if max_panos is not None:
        panos = panos[:max_panos]

    images_dir.mkdir(parents=True, exist_ok=True)
    remap_cache: dict[tuple[int, int], list] = {}
    focal_px: float | None = None
    gps: dict[str, tuple] = {}

    print(f"[1/3] Convirtiendo {len(panos)} panoramas x {len(angles)} vistas "
          f"= {len(panos) * len(angles)} imágenes perspectivas ({out_size}px)...")
    t0 = time.time()
    for k, pano_path in enumerate(panos, 1):
        equi = cv2.imread(str(pano_path), cv2.IMREAD_COLOR)
        if equi is None:
            print(f"   (aviso) no pude leer {pano_path.name}, la salteo")
            continue
        h, w = equi.shape[:2]
        if (w, h) not in remap_cache:
            maps = []
            for yaw, pitch in angles:
                mx, my, f = _build_remap(w, h, out_size, fov_deg, yaw, pitch)
                maps.append((yaw, pitch, mx, my))
                focal_px = f
            remap_cache[(w, h)] = maps

        stem = pano_path.stem
        coord = read_gps(pano_path)
        if coord is not None:
            gps[stem] = coord
        for yaw, pitch, mx, my in remap_cache[(w, h)]:
            view = cv2.remap(equi, mx, my, interpolation=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_WRAP)
            name = f"{stem}__y{int(yaw):03d}_p{int(pitch):+03d}.jpg"
            cv2.imwrite(str(images_dir / name), view, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if k % 10 == 0 or k == len(panos):
            print(f"   {k}/{len(panos)} panoramas  ({time.time() - t0:.0f}s)")

    assert focal_px is not None
    meta = {"focal_px": focal_px, "out_size": out_size, "gps": gps}
    (images_dir.parent / "meta.json").write_text(json.dumps(meta))
    print(f"      focal={focal_px:.2f}px  cx=cy={out_size / 2:.1f}  "
          f"GPS en {len(gps)}/{len(panos)} panoramas")
    return focal_px, gps


# --------------------------------------------------------------------------- #
# PASO 2 — SfM disperso con pycolmap (CPU)
# --------------------------------------------------------------------------- #
def _write_gps_priors(database_path: Path, enu: dict[str, list]) -> int:
    """Escribe un prior de posición (ENU, metros) por imagen según su panorama.

    Cada vista hereda el centro GPS de su panorama (el nombre es <stem>__y..._p...).
    Devuelve cuántos priors se escribieron. Robusto: ante cualquier problema de
    API, no rompe el pipeline (devuelve 0).
    """
    if not enu:
        return 0
    try:
        db = pycolmap.Database.open(str(database_path))
        count = 0
        for img in db.read_all_images():
            stem = img.name.split("__")[0]
            pos = enu.get(stem)
            if pos is None:
                continue
            pp = pycolmap.PosePrior(
                position=[float(pos[0]), float(pos[1]), float(pos[2])],
                coordinate_system=pycolmap.PosePriorCoordinateSystem.CARTESIAN,
            )
            # Covarianza del prior (m^2): sin esto el bundle adjustment NO usa los
            # priors para anclar las poses ("No pose priors with valid covariance").
            # GPS de dron: ~2.5 m en horizontal, ~5 m en altura (isotrópica por eje).
            pp.position_covariance = np.diag([6.25, 6.25, 25.0])
            # pycolmap 4.x asocia los priors a datos de frame, no a image_id:
            # identificamos la imagen por su data_id dentro del modelo de rigs/frames.
            pp.corr_data_id = img.data_id
            db.write_pose_prior(pp, False)
            count += 1
        db.close()
        return count
    except Exception as e:
        print(f"      (aviso) no pude escribir priors de GPS: {e}")
        return 0


def run_sfm(images_dir: Path, workdir: Path, *, matcher: str, strong_features: bool,
            max_neighbors: int) -> Path:
    database_path = workdir / "database.db"
    sparse_dir = workdir / "sparse"
    if database_path.exists():
        database_path.unlink()
    if sparse_dir.exists():
        shutil.rmtree(sparse_dir)
    sparse_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((images_dir.parent / "meta.json").read_text())
    focal_px, out_size = meta["focal_px"], meta["out_size"]
    gps = {k: tuple(v) for k, v in meta["gps"].items()}
    c = out_size / 2.0
    cam_params = [focal_px, focal_px, c, c]  # PINHOLE: fx, fy, cx, cy

    # ---- Feature extraction (CPU, cámara única, intrínsecos conocidos) ----
    print("[2/3] Extrayendo features (SIFT, CPU)...")
    t0 = time.time()
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    reader.camera_params = ",".join(str(v) for v in cam_params)

    feat = pycolmap.FeatureExtractionOptions()
    feat.use_gpu = False
    feat.max_image_size = max(out_size, 3200)
    feat.sift.max_num_features = 8192          # más puntos (default 8192 ya alto; lo fijamos)
    if strong_features:
        # Más robusto para estructura reticulada repetitiva (más lento en CPU).
        feat.sift.estimate_affine_shape = True
        feat.sift.domain_size_pooling = True

    pycolmap.extract_features(
        database_path=database_path, image_path=images_dir,
        camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader,
        extraction_options=feat, device=pycolmap.Device.cpu,
    )
    print(f"      features listas ({time.time() - t0:.0f}s)")

    # ---- Priors de GPS ----
    enu = gps_to_local_enu(gps)
    n_priors = _write_gps_priors(database_path, enu)
    print(f"      priors de posición (GPS) escritos: {n_priors}")

    # ---- Matching (CPU) ----
    if matcher == "spatial" and n_priors == 0:
        print("      (aviso) sin GPS => cambio 'spatial' por 'exhaustive'")
        matcher = "exhaustive"
    print(f"      matching: {matcher} (CPU)...")
    t0 = time.time()
    mo = pycolmap.FeatureMatchingOptions()
    mo.use_gpu = False
    mo.sift.max_ratio = 0.85  # un poco más permisivo; la verificación geométrica filtra
    if matcher == "spatial":
        pair = pycolmap.SpatialPairingOptions()
        pair.max_num_neighbors = max_neighbors
        pair.ignore_z = False  # la altura importa: el dron sube por la torre
        pycolmap.match_spatial(database_path=database_path, matching_options=mo,
                               pairing_options=pair, device=pycolmap.Device.cpu)
    elif matcher == "sequential":
        pycolmap.match_sequential(database_path=database_path, matching_options=mo,
                                  device=pycolmap.Device.cpu)
    else:
        pycolmap.match_exhaustive(database_path=database_path, matching_options=mo,
                                  device=pycolmap.Device.cpu)
    print(f"      matching listo ({time.time() - t0:.0f}s)")

    # ---- Mapping incremental ----
    print("[3/3] Reconstrucción incremental (SfM)...")
    t0 = time.time()
    opts = pycolmap.IncrementalPipelineOptions()
    opts.ba_refine_focal_length = False     # intrínsecos conocidos => fijos
    opts.ba_refine_principal_point = False
    opts.ba_refine_extra_params = False
    opts.ba_use_gpu = False
    opts.min_model_size = 5
    if n_priors > 0:                        # usar el GPS para anclar las poses
        opts.use_prior_position = True
        opts.use_robust_loss_on_prior_position = True

    recs = pycolmap.incremental_mapping(
        database_path=database_path, image_path=images_dir,
        output_path=sparse_dir, options=opts,
    )
    print(f"      mapping listo ({time.time() - t0:.0f}s)")
    if not recs:
        sys.exit("El SfM no reconstruyó ningún modelo. Probá más panoramas, "
                 "--matcher exhaustive, o subí --out-size.")
    best_id = max(recs, key=lambda k: recs[k].num_reg_images())
    best = recs[best_id]
    print(f"      modelos: {len(recs)}  |  mejor #{best_id}: "
          f"{best.num_reg_images()} imágenes, {best.num_points3D()} puntos 3D")
    return sparse_dir / str(best_id)


# --------------------------------------------------------------------------- #
# PASO 3 — Export
# --------------------------------------------------------------------------- #
def export_results(model_dir: Path, workdir: Path) -> None:
    rec = pycolmap.Reconstruction(model_dir)
    ply_path = workdir / "sparse" / "points.ply"
    rec.export_PLY(str(ply_path))
    summary = (
        f"Reconstrucción T02 (sparse)\n"
        f"  imágenes registradas: {rec.num_reg_images()}\n"
        f"  puntos 3D:            {rec.num_points3D()}\n"
        f"  cámaras:              {rec.num_cameras()}\n"
        f"  nube:                 {ply_path}\n"
    )
    (workdir / "summary.txt").write_text(summary, encoding="utf-8")
    print("\n" + summary)
    print(f"Abrí la nube en MeshLab/CloudCompare: {ply_path}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--workdir", type=Path, default=DEFAULT_WORKDIR)
    ap.add_argument("--out-size", type=int, default=1280,
                    help="Lado (px) de cada vista perspectiva cuadrada")
    ap.add_argument("--fov", type=float, default=90.0, help="FOV horizontal (grados)")
    ap.add_argument("--yaw-steps", type=int, default=8,
                    help="Cantidad de vistas en el anillo horizontal por panorama")
    ap.add_argument("--up-ring", action="store_true", default=True,
                    help="Agregar un anillo de vistas inclinadas hacia arriba")
    ap.add_argument("--no-up-ring", dest="up_ring", action="store_false")
    ap.add_argument("--up-pitch", type=float, default=30.0,
                    help="Inclinación (grados) del anillo superior")
    ap.add_argument("--matcher", choices=["spatial", "exhaustive", "sequential"],
                    default="spatial",
                    help="spatial (GPS, escalable) / exhaustive (robusto, pocas panos)")
    ap.add_argument("--max-neighbors", type=int, default=30,
                    help="Vecinos por imagen en el matching spatial")
    ap.add_argument("--no-strong-features", dest="strong_features",
                    action="store_false", default=True,
                    help="Desactivar affine-shape/DSP (más rápido, menos robusto)")
    ap.add_argument("--max-panos", type=int, default=None,
                    help="Usar solo las primeras N panoramas (para tests)")
    ap.add_argument("--only-convert", action="store_true")
    ap.add_argument("--reuse-views", action="store_true",
                    help="No re-generar las vistas si ya existen")
    args = ap.parse_args()

    images_dir = args.workdir / "images"
    angles = view_angles(args.yaw_steps, args.up_ring, args.up_pitch)

    if args.reuse_views and images_dir.exists() and any(images_dir.iterdir()):
        print(f"[1/3] Reusando vistas existentes en {images_dir}")
    else:
        if images_dir.exists():
            shutil.rmtree(images_dir)
        convert_panoramas(args.input, images_dir, out_size=args.out_size,
                          fov_deg=args.fov, max_panos=args.max_panos, angles=angles)
    if args.only_convert:
        print("Listo (solo conversión).")
        return

    model_dir = run_sfm(images_dir, args.workdir, matcher=args.matcher,
                        strong_features=args.strong_features,
                        max_neighbors=args.max_neighbors)
    export_results(model_dir, args.workdir)


if __name__ == "__main__":
    main()
