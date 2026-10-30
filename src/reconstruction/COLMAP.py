"""
COLMAP.py — Reconstrucción 3D de la torre T02 a partir de panorámicas equirectangulares.

Flujo completo (todo en Python, CPU, sin GPU NVIDIA):

    1. Convertir cada panorámica equirectangular (equirect 2:1) en VARIAS vistas
       perspectivas virtuales (pinhole).  COLMAP/pycolmap asumen cámara perspectiva,
       por eso este paso es OBLIGATORIO: no se puede meter la equirectangular directo.
    2. Correr Structure-from-Motion (SfM) disperso con pycolmap:
          extract_features  ->  matching  ->  incremental_mapping
       usando intrínsecos PINHOLE CONOCIDOS y FIJOS (los calculamos nosotros al
       renderizar las vistas, así que no hay que estimarlos).
    3. Exportar la nube dispersa a .ply + un resumen de la reconstrucción.

NO hay paso denso (MVS): en pycolmap/COLMAP requiere CUDA y acá no hay GPU NVIDIA.
El entregable es la nube DISPERSA + las poses de cámara.

Requisitos (ya instalados en el .venv):  pycolmap (4.x), opencv (cv2), numpy.

Uso típico (primero un test con pocas panorámicas, después todo):

    # Test rápido con 15 panos para ver que el flujo corre de punta a punta:
    python COLMAP.py --max-panos 15

    # Corrida completa:
    python COLMAP.py

    # Solo re-hacer la conversión (saltear SfM):
    python COLMAP.py --only-convert

Abrí el resultado (workdir/sparse/points.ply) en MeshLab o CloudCompare.
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

try:
    import pycolmap
except ImportError:  # pragma: no cover
    sys.exit("Falta pycolmap en el entorno. Activá el .venv e instalá pycolmap.")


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
    # Fallback: si no se encuentra, usamos la carpeta del archivo.
    return here.parent


REPO = _find_repo_root()
DEFAULT_INPUT = REPO / "data" / "raw" / "T02" / "panoramic"
DEFAULT_WORKDIR = REPO / "artifacts" / "colmap_T02"


# --------------------------------------------------------------------------- #
# PASO 1 — Conversión equirectangular -> vistas perspectivas (pinhole)
# --------------------------------------------------------------------------- #
#
# Idea: una panorámica equirectangular cubre 360° en horizontal y 180° en
# vertical. Nos paramos en el centro de la esfera y "sacamos fotos" virtuales
# apuntando en distintas direcciones (yaw/pitch). Cada foto virtual es una
# imagen perspectiva normal, con intrínsecos que NOSOTROS elegimos.
#
# Focal en píxeles a partir del FOV horizontal:
#       f = (W / 2) / tan(FOV_h / 2)
# Principal point en el centro: cx = W/2, cy = H/2.
# Todas las vistas se generan con el MISMO W, H y FOV => UNA sola cámara
# (camera_mode = SINGLE), con intrínsecos exactos y conocidos.


def _rotation_yaw_pitch(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Matriz de rotación mundo<-cámara para un dado yaw (eje Y) y pitch (eje X).

    Convención del mundo:  +X derecha, +Y arriba, +Z adelante (lon=0, lat=0).
    yaw gira alrededor del eje vertical Y; pitch inclina arriba/abajo (eje X).
    """
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)

    r_yaw = np.array(
        [[math.cos(yaw), 0.0, math.sin(yaw)],
         [0.0, 1.0, 0.0],
         [-math.sin(yaw), 0.0, math.cos(yaw)]],
        dtype=np.float64,
    )
    r_pitch = np.array(
        [[1.0, 0.0, 0.0],
         [0.0, math.cos(pitch), -math.sin(pitch)],
         [0.0, math.sin(pitch), math.cos(pitch)]],
        dtype=np.float64,
    )
    return r_yaw @ r_pitch


def _build_remap(equi_w: int, equi_h: int, out_size: int, fov_deg: float,
                 yaw_deg: float, pitch_deg: float):
    """Precalcula los mapas (map_x, map_y) para cv2.remap de UNA vista virtual.

    Devuelve además la focal en píxeles (fx == fy) de esa vista.
    """
    f = (out_size / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    cx = cy = out_size / 2.0

    # Grilla de píxeles de la imagen de salida.
    j, i = np.meshgrid(np.arange(out_size), np.arange(out_size), indexing="ij")
    # Rayos en coordenadas de cámara (+x derecha, +y abajo, +z adelante).
    xc = (i - cx) / f
    yc = (j - cy) / f
    zc = np.ones_like(xc)

    # Pasar a convención de mundo (invertimos Y porque en la imagen crece hacia abajo).
    dirs = np.stack([xc, -yc, zc], axis=-1)  # (H, W, 3)
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)

    # Rotar según la orientación de la cámara virtual.
    rot = _rotation_yaw_pitch(yaw_deg, pitch_deg)
    world = dirs @ rot.T  # (H, W, 3)

    xw, yw, zw = world[..., 0], world[..., 1], world[..., 2]

    # Dirección del mundo -> longitud/latitud -> píxel de la equirectangular.
    lon = np.arctan2(xw, zw)          # [-pi, pi], 0 en +Z
    lat = np.arcsin(np.clip(yw, -1.0, 1.0))  # [-pi/2, pi/2], + hacia arriba

    map_x = (lon / (2.0 * math.pi) + 0.5) * equi_w
    map_y = (0.5 - lat / math.pi) * equi_h

    return map_x.astype(np.float32), map_y.astype(np.float32), f


def _default_view_angles() -> list[tuple[float, float]]:
    """Direcciones (yaw, pitch) de las vistas virtuales por panorámica.

    Anillo horizontal cada 60° (6 vistas, solape generoso para el matcher) a
    pitch 0, más un anillo inclinado 25° hacia arriba para captar la parte alta
    de la torre. Total: 12 vistas por panorámica.

    Ajustá esta lista si querés menos/más vistas (menos = SfM más rápido).
    """
    yaws = [0, 60, 120, 180, 240, 300]
    angles = [(y, 0.0) for y in yaws]
    angles += [(y, 25.0) for y in yaws]
    return angles


def convert_panoramas(input_dir: Path, images_dir: Path, *, out_size: int,
                      fov_deg: float, max_panos: int | None) -> None:
    """Convierte todas las equirectangulares de input_dir en vistas pinhole.

    Cada archivo de salida se llama  <nombre_pano>__y<yaw>_p<pitch>.jpg
    para poder rastrear de qué panorámica y dirección vino.
    """
    panos = sorted(input_dir.glob("*.JPG")) + sorted(input_dir.glob("*.jpg"))
    panos = sorted(set(panos))
    if not panos:
        sys.exit(f"No encontré imágenes .JPG en {input_dir}")
    if max_panos is not None:
        panos = panos[:max_panos]

    angles = _default_view_angles()
    images_dir.mkdir(parents=True, exist_ok=True)

    # Los mapas de remap dependen solo del tamaño de la equirect + ángulo, no
    # del contenido. Los cacheamos por tamaño de equirectangular.
    remap_cache: dict[tuple[int, int], list] = {}
    focal_px: float | None = None

    print(f"[1/3] Convirtiendo {len(panos)} panorámicas x {len(angles)} vistas "
          f"= {len(panos) * len(angles)} imágenes perspectivas...")

    for n, pano_path in enumerate(panos, 1):
        equi = cv2.imread(str(pano_path), cv2.IMREAD_COLOR)
        if equi is None:
            print(f"   (aviso) no pude leer {pano_path.name}, la salteo")
            continue
        h, w = equi.shape[:2]

        key = (w, h)
        if key not in remap_cache:
            maps = []
            for yaw, pitch in angles:
                mx, my, f = _build_remap(w, h, out_size, fov_deg, yaw, pitch)
                maps.append((yaw, pitch, mx, my))
                focal_px = f
            remap_cache[key] = maps

        stem = pano_path.stem
        for yaw, pitch, mx, my in remap_cache[key]:
            view = cv2.remap(equi, mx, my, interpolation=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_WRAP)
            out_name = f"{stem}__y{int(yaw):03d}_p{int(pitch):+03d}.jpg"
            cv2.imwrite(str(images_dir / out_name), view,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"   {n}/{len(panos)}  {stem}")

    # Guardamos la focal calculada para usarla como intrínseco fijo en el SfM.
    assert focal_px is not None
    (images_dir.parent / "focal_px.txt").write_text(str(focal_px))
    print(f"      focal (px) = {focal_px:.3f}  |  cx=cy={out_size / 2:.1f}  "
          f"|  tamaño vista = {out_size}x{out_size}")


# --------------------------------------------------------------------------- #
# PASO 2 — Structure-from-Motion disperso con pycolmap (CPU)
# --------------------------------------------------------------------------- #

def run_sfm(images_dir: Path, workdir: Path, *, out_size: int, matcher: str) -> Path:
    """Corre extract_features -> matching -> incremental_mapping.

    Devuelve la ruta a la carpeta sparse con la MEJOR reconstrucción.
    """
    database_path = workdir / "database.db"
    sparse_dir = workdir / "sparse"
    if database_path.exists():
        database_path.unlink()  # base limpia en cada corrida
    sparse_dir.mkdir(parents=True, exist_ok=True)

    focal_px = float((images_dir.parent / "focal_px.txt").read_text())
    c = out_size / 2.0
    # Modelo PINHOLE: params = [fx, fy, cx, cy]. fx == fy porque la vista es cuadrada.
    cam_params = [focal_px, focal_px, c, c]

    # ---- Feature extraction (CPU, cámara única con intrínsecos conocidos) ----
    print("[2/3] Extrayendo features (SIFT, CPU)...")
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    reader.camera_params = ",".join(str(v) for v in cam_params)

    feat_opts = pycolmap.FeatureExtractionOptions()
    feat_opts.use_gpu = False
    # Las vistas ya son chicas; no hace falta recortar más.
    feat_opts.max_image_size = max(out_size, 3200)

    pycolmap.extract_features(
        database_path=database_path,
        image_path=images_dir,
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader,
        extraction_options=feat_opts,
        device=pycolmap.Device.cpu,
    )

    # ---- Matching (CPU) ----
    print(f"      matching: {matcher} (CPU)...")
    match_opts = pycolmap.FeatureMatchingOptions()
    match_opts.use_gpu = False
    if matcher == "sequential":
        pycolmap.match_sequential(
            database_path=database_path,
            matching_options=match_opts,
            device=pycolmap.Device.cpu,
        )
    else:  # exhaustive (robusto; lento con muchas imágenes — probá primero con --max-panos)
        pycolmap.match_exhaustive(
            database_path=database_path,
            matching_options=match_opts,
            device=pycolmap.Device.cpu,
        )

    # ---- Mapping incremental ----
    print("[3/3] Reconstrucción incremental (SfM)...")
    opts = pycolmap.IncrementalPipelineOptions()
    # Intrínsecos CONOCIDOS y exactos => los dejamos FIJOS (no refinar en el BA).
    opts.ba_refine_focal_length = False
    opts.ba_refine_principal_point = False
    opts.ba_refine_extra_params = False
    opts.ba_use_gpu = False

    reconstructions = pycolmap.incremental_mapping(
        database_path=database_path,
        image_path=images_dir,
        output_path=sparse_dir,
        options=opts,
    )
    if not reconstructions:
        sys.exit("El SfM no logró reconstruir ningún modelo. Revisá el solape "
                 "entre vistas (bajá el paso de yaw / subí el FOV) o probá "
                 "con más panorámicas.")

    # Elegimos el modelo con más imágenes registradas.
    best_id = max(reconstructions,
                  key=lambda k: reconstructions[k].num_reg_images())
    best = reconstructions[best_id]
    print(f"      modelos: {len(reconstructions)}  |  elegido #{best_id}: "
          f"{best.num_reg_images()} imágenes, {best.num_points3D()} puntos 3D")
    return sparse_dir / str(best_id)


# --------------------------------------------------------------------------- #
# PASO 3 — Export a .ply + resumen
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
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                    help="Carpeta con las panorámicas equirectangulares (.JPG)")
    ap.add_argument("--workdir", type=Path, default=DEFAULT_WORKDIR,
                    help="Carpeta de salida (vistas + database + sparse)")
    ap.add_argument("--out-size", type=int, default=1600,
                    help="Lado (px) de cada vista perspectiva cuadrada")
    ap.add_argument("--fov", type=float, default=90.0,
                    help="FOV horizontal (grados) de cada vista virtual")
    ap.add_argument("--matcher", choices=["exhaustive", "sequential"],
                    default="exhaustive",
                    help="Estrategia de matching (exhaustive = robusto pero lento)")
    ap.add_argument("--max-panos", type=int, default=None,
                    help="Usar solo las primeras N panorámicas (para tests)")
    ap.add_argument("--only-convert", action="store_true",
                    help="Solo hacer la conversión equirect->pinhole y salir")
    ap.add_argument("--reuse-views", action="store_true",
                    help="No re-generar las vistas si ya existen (saltea paso 1)")
    args = ap.parse_args()

    images_dir = args.workdir / "images"

    # ---- Paso 1 ----
    if args.reuse_views and images_dir.exists() and any(images_dir.iterdir()):
        print(f"[1/3] Reusando vistas existentes en {images_dir}")
    else:
        if images_dir.exists():
            shutil.rmtree(images_dir)
        convert_panoramas(args.input, images_dir, out_size=args.out_size,
                          fov_deg=args.fov, max_panos=args.max_panos)

    if args.only_convert:
        print("Listo (solo conversión).")
        return

    # ---- Pasos 2 y 3 ----
    model_dir = run_sfm(images_dir, args.workdir,
                        out_size=args.out_size, matcher=args.matcher)
    export_results(model_dir, args.workdir)


if __name__ == "__main__":
    main()
