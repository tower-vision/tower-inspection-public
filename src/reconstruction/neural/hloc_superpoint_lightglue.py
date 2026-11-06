"""
hloc_superpoint_lightglue.py — Reconstrucción SfM de T02 con features y matching
APRENDIDOS (SuperPoint + LightGlue) sobre el framework hloc, como alternativa al
SIFT clásico de ../COLMAP.py.

Idea (Opción 1 del README de esta carpeta): mantener el pipeline SfM de COLMAP,
pero reemplazar las dos piezas más débiles para la estructura reticulada
repetitiva de la torre:

    SIFT            -> SuperPoint   (detector + descriptor aprendido)
    ratio-test SIFT -> LightGlue    (matcher aprendido, atención)

El resto (verificación geométrica, triangulación, mapping incremental y bundle
adjustment) lo sigue haciendo COLMAP/pycolmap, con intrínsecos PINHOLE conocidos
y fijos (los mismos que calculó COLMAP.py al renderizar las vistas).

ENTRADA: la carpeta de vistas perspectivas que YA genera COLMAP.py
(``<workdir>/images`` + ``<workdir>/meta.json`` con focal/out_size). Es decir,
primero corré COLMAP.py (aunque sea solo la conversión con --only-convert) y
después este script apunta a esas mismas vistas, para que la comparación
SIFT vs. SuperPoint+LightGlue sea sobre EXACTAMENTE las mismas imágenes.

SALIDA: nube dispersa .ply + summary.txt con las métricas, en un workdir propio
(por defecto artifacts/hloc_T02_best100) para no pisar la corrida de COLMAP.

------------------------------------------------------------------------------
REQUIERE GPU (CUDA). En tu máquina sin GPU NVIDIA esto NO corre: se ejecuta en
Google Colab / Kaggle. Instalación (una vez, en el entorno con GPU):

    pip install torch torchvision
    pip install "git+https://github.com/cvg/Hierarchical-Localization.git"

hloc arrastra pycolmap, SuperPoint y LightGlue. Verificá que torch vea la GPU:
    python -c "import torch; print(torch.cuda.is_available())"
------------------------------------------------------------------------------

Uso:
    # 1) generar las vistas con COLMAP.py (si no existen todavía):
    python src/reconstruction/COLMAP.py --input artifacts/best100_T02 \
        --workdir artifacts/colmap_T02_best100 --only-convert

    # 2) reconstrucción neuronal sobre esas mismas vistas:
    python src/reconstruction/neural/hloc_superpoint_lightglue.py \
        --images artifacts/colmap_T02_best100/images \
        --workdir artifacts/hloc_T02_best100

    # comparar contra el summary de COLMAP (SIFT):
    python src/reconstruction/neural/hloc_superpoint_lightglue.py \
        --images artifacts/colmap_T02_best100/images \
        --workdir artifacts/hloc_T02_best100 \
        --compare artifacts/colmap_T02_best100/summary.txt
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

try:
    import pycolmap
except ImportError:  # pragma: no cover
    sys.exit("Falta pycolmap. Instalá hloc (arrastra pycolmap) en el entorno con GPU.")

# hloc se importa dentro de run_hloc() para que --help funcione sin tenerlo
# instalado (en tu máquina local sin GPU no está; vive en Colab).


# --------------------------------------------------------------------------- #
# Rutas por defecto (misma lógica que COLMAP.py: subir hasta encontrar data/raw).
# --------------------------------------------------------------------------- #
def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for base in [here.parent, *here.parents]:
        if (base / "data" / "raw").is_dir():
            return base
    return here.parents[3] if len(here.parents) >= 4 else here.parent


REPO = _find_repo_root()
DEFAULT_IMAGES = REPO / "artifacts" / "colmap_T02_best100" / "images"
DEFAULT_WORKDIR = REPO / "artifacts" / "hloc_T02_best100"

# Nombres de las configuraciones de hloc que implementan la Opción 1.
FEATURE_CONF = "superpoint_max"        # SuperPoint (variante de más puntos)
MATCHER_CONF = "superpoint+lightglue"  # LightGlue sobre descriptores SuperPoint


# --------------------------------------------------------------------------- #
# Intrínsecos: los leemos del meta.json que dejó COLMAP.py al renderizar.
# --------------------------------------------------------------------------- #
def read_intrinsics(images_dir: Path) -> tuple[str, list[float]]:
    """Devuelve (camera_model, camera_params) PINHOLE a partir de meta.json.

    meta.json lo escribe COLMAP.py y tiene focal_px y out_size. PINHOLE usa
    params = [fx, fy, cx, cy] con fx=fy=focal y cx=cy=out_size/2.
    """
    meta_path = images_dir.parent / "meta.json"
    if not meta_path.exists():
        sys.exit(
            f"No encontré {meta_path}. Generá primero las vistas con COLMAP.py "
            f"(--only-convert), este script reconstruye sobre esas mismas vistas."
        )
    meta = json.loads(meta_path.read_text())
    f = float(meta["focal_px"])
    c = float(meta["out_size"]) / 2.0
    return "PINHOLE", [f, f, c, c]


def list_images(images_dir: Path) -> list[str]:
    """Rutas relativas (como las espera hloc) de todas las vistas .jpg/.JPG."""
    exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
    imgs = [p for p in sorted(images_dir.iterdir())
            if p.is_file() and p.suffix in exts]
    if not imgs:
        sys.exit(f"No hay imágenes en {images_dir}")
    return [p.relative_to(images_dir).as_posix() for p in imgs]


# --------------------------------------------------------------------------- #
# Pipeline hloc: SuperPoint -> pares exhaustivos -> LightGlue -> mapping COLMAP
# --------------------------------------------------------------------------- #
def run_hloc(images_dir: Path, workdir: Path, *, fix_intrinsics: bool) -> Path:
    # Import tardío: solo acá necesitamos hloc (y la GPU).
    try:
        from hloc import (
            extract_features,
            match_features,
            pairs_from_exhaustive,
            reconstruction,
        )
    except ImportError:  # pragma: no cover
        sys.exit(
            "Falta hloc. Instalalo en el entorno con GPU:\n"
            '  pip install "git+https://github.com/cvg/Hierarchical-Localization.git"'
        )

    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True, exist_ok=True)

    sfm_pairs = workdir / "pairs-exhaustive.txt"
    features = workdir / "features.h5"
    matches = workdir / "matches.h5"
    sfm_dir = workdir / "sparse"

    references = list_images(images_dir)
    camera_model, camera_params = read_intrinsics(images_dir)
    print(f"[hloc] {len(references)} vistas | intrínsecos {camera_model} "
          f"fx={camera_params[0]:.1f} cx={camera_params[2]:.1f}")

    feature_conf = extract_features.confs[FEATURE_CONF]
    matcher_conf = match_features.confs[MATCHER_CONF]

    # 1) SuperPoint sobre todas las vistas.
    print(f"\n========== ETAPA 1/3: FEATURES SuperPoint ({FEATURE_CONF}) ==========")
    t0 = time.time()
    extract_features.main(
        feature_conf, images_dir, image_list=references, feature_path=features
    )
    print(f"   features listas ({time.time() - t0:.0f}s)")

    # 2) Pares exhaustivos (todas contra todas) + matching LightGlue.
    print(f"\n========== ETAPA 2/3: MATCHING LightGlue (exhaustivo) ==========")
    t0 = time.time()
    pairs_from_exhaustive.main(sfm_pairs, image_list=references)
    match_features.main(
        matcher_conf, sfm_pairs, features=features, matches=matches
    )
    print(f"   matching listo ({time.time() - t0:.0f}s)")

    # 3) Reconstrucción incremental con COLMAP, intrínsecos PINHOLE fijos.
    print(f"\n========== ETAPA 3/3: RECONSTRUCCION INCREMENTAL (COLMAP) ==========")
    t0 = time.time()
    image_options = {"camera_model": camera_model,
                     "camera_params": ",".join(str(v) for v in camera_params)}
    mapper_options = {}
    if fix_intrinsics:  # intrínsecos conocidos => no refinarlos en el BA
        mapper_options = {
            "ba_refine_focal_length": False,
            "ba_refine_principal_point": False,
            "ba_refine_extra_params": False,
        }

    model = reconstruction.main(
        sfm_dir, images_dir, sfm_pairs, features, matches,
        image_list=references,
        camera_mode=pycolmap.CameraMode.SINGLE,
        image_options=image_options,
        mapper_options=mapper_options,
    )
    print(f"   mapping listo ({time.time() - t0:.0f}s)")
    if model is None:
        sys.exit("hloc no reconstruyó ningún modelo. Revisá que haya GPU y matches.")
    return sfm_dir


# --------------------------------------------------------------------------- #
# Export + métricas (mismo formato que COLMAP.py para comparar directo).
# --------------------------------------------------------------------------- #
def export_results(model_dir: Path, workdir: Path, compare: Path | None) -> None:
    rec = pycolmap.Reconstruction(model_dir)
    ply_path = workdir / "sparse" / "points.ply"
    rec.export_PLY(str(ply_path))

    try:
        mean_err = rec.compute_mean_reprojection_error()
    except Exception:
        mean_err = float("nan")

    summary = (
        f"Reconstrucción T02 (sparse) — SuperPoint + LightGlue (hloc)\n"
        f"  imágenes registradas: {rec.num_reg_images()}\n"
        f"  puntos 3D:            {rec.num_points3D()}\n"
        f"  cámaras:              {rec.num_cameras()}\n"
        f"  error reproyección:   {mean_err:.3f} px\n"
        f"  nube:                 {ply_path}\n"
    )
    (workdir / "summary.txt").write_text(summary, encoding="utf-8")
    print("\n" + summary)

    if compare is not None and Path(compare).exists():
        print("---- Comparación con COLMAP (SIFT) ----")
        print(Path(compare).read_text(encoding="utf-8"))
    print(f"Abrí la nube en MeshLab/CloudCompare: {ply_path}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--images", type=Path, default=DEFAULT_IMAGES,
                    help="Carpeta de vistas perspectivas generadas por COLMAP.py")
    ap.add_argument("--workdir", type=Path, default=DEFAULT_WORKDIR,
                    help="Carpeta de salida (se recrea)")
    ap.add_argument("--no-fix-intrinsics", dest="fix_intrinsics",
                    action="store_false", default=True,
                    help="Dejar que el BA refine los intrínsecos (por defecto fijos)")
    ap.add_argument("--compare", type=Path, default=None,
                    help="summary.txt de COLMAP para imprimir al lado del resultado")
    args = ap.parse_args()

    model_dir = run_hloc(args.images, args.workdir,
                         fix_intrinsics=args.fix_intrinsics)
    export_results(model_dir, args.workdir, args.compare)


if __name__ == "__main__":
    main()
