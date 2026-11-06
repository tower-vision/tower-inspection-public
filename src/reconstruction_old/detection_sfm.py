# -*- coding: utf-8 -*-
"""Reconstrucción 3D (SfM) a partir de las fotos PERSPECTIVAS de `detection`.

A diferencia de COLMAP.py (que corta panoramas en vistas con centro óptico
compartido), acá cada foto ya es una perspectiva tomada desde una posición
distinta del dron → hay base/paralaje real entre fotos. No se convierte nada:
se alimenta pycolmap directamente con las imágenes.

- Cámara única (todas la misma: FC9184), intrínsecos iniciales del EXIF y
  refinados por el bundle adjustment (modelo SIMPLE_RADIAL, con distorsión).
- Matching exhaustivo por default (168 fotos ≈ 14k pares, barato en CPU).
- Priors de GPS (EXIF) para anclar escala y poses.

Uso:
    python src/reconstruction/detection_sfm.py --input data/raw/T02/detection \
        --workdir artifacts/detection_T02 --matcher exhaustive
    # prueba rápida con una secuencia contigua de 40 fotos:
    python src/reconstruction/detection_sfm.py --max-images 40
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np

# Reusamos helpers (y el silenciado de logs + import de pycolmap) de COLMAP.py.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pycolmap  # noqa: E402  (COLMAP.py ya configuró GLOG antes de importarlo)
from COLMAP import (  # noqa: E402
    read_gps, gps_to_local_enu, Heartbeat, REPO,
)

DEFAULT_INPUT = REPO / "data" / "raw" / "T02" / "detection"
DEFAULT_WORKDIR = REPO / "artifacts" / "detection_T02"


def collect_images(input_dir: Path, max_images: int | None, workdir: Path) -> Path:
    """Devuelve la carpeta de imágenes a usar. Si hay --max-images, copia las
    primeras N (orden por nombre = orden temporal) a un staging contiguo."""
    imgs = sorted(list(input_dir.glob("*.JPG")) + list(input_dir.glob("*.jpg")))
    if not imgs:
        sys.exit(f"No encontré imágenes .JPG en {input_dir}")
    if max_images is None or max_images >= len(imgs):
        print(f"[ETAPA 1/4] usando {len(imgs)} fotos de detection: {input_dir}")
        return input_dir
    sel = imgs[:max_images]
    stage = workdir / "images"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)
    for p in sel:
        shutil.copy2(p, stage / p.name)
    print(f"[ETAPA 1/4] subset contiguo de {len(sel)} fotos -> {stage}")
    return stage


def read_all_gps(image_dir: Path) -> dict:
    """{stem: (lat,lon,alt)} para las fotos con GPS en el EXIF."""
    gps = {}
    for p in sorted(list(image_dir.glob("*.JPG")) + list(image_dir.glob("*.jpg"))):
        c = read_gps(p)
        if c is not None:
            gps[p.stem] = c
    return gps


def write_priors(database_path: Path, enu: dict) -> int:
    """Escribe un prior de posición (ENU, metros) por imagen, identificando la
    imagen por el stem de su nombre (las fotos de detection no llevan sufijo)."""
    if not enu:
        return 0
    try:
        db = pycolmap.Database.open(str(database_path))
        count = 0
        for img in db.read_all_images():
            pos = enu.get(Path(img.name).stem)
            if pos is None:
                continue
            pp = pycolmap.PosePrior(
                position=[float(pos[0]), float(pos[1]), float(pos[2])],
                coordinate_system=pycolmap.PosePriorCoordinateSystem.CARTESIAN,
            )
            pp.position_covariance = np.diag([6.25, 6.25, 25.0])
            pp.corr_data_id = img.data_id
            db.write_pose_prior(pp, False)
            count += 1
        db.close()
        return count
    except Exception as e:
        print(f"      (aviso) no pude escribir priors de GPS: {e}")
        return 0


def run(image_dir: Path, workdir: Path, matcher: str, strong_features: bool) -> None:
    database_path = workdir / "database.db"
    sparse_dir = workdir / "sparse"
    if database_path.exists():
        database_path.unlink()
    if sparse_dir.exists():
        shutil.rmtree(sparse_dir)
    sparse_dir.mkdir(parents=True, exist_ok=True)

    # ---- Features (CPU, cámara única, intrínsecos del EXIF) ----
    print("\n========== ETAPA 2/4: EXTRACCION DE FEATURES (SIFT, CPU) ==========")
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "SIMPLE_RADIAL"  # perspectiva + 1 término de distorsión
    # sin camera_params => pycolmap toma la focal del EXIF (FocalLengthIn35mm)

    feat = pycolmap.FeatureExtractionOptions()
    feat.use_gpu = False
    feat.max_image_size = 3200
    feat.sift.max_num_features = 8192
    if strong_features:
        feat.sift.estimate_affine_shape = True
        feat.sift.domain_size_pooling = True

    with Heartbeat("extrayendo features"):
        pycolmap.extract_features(
            database_path=database_path, image_path=image_dir,
            camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader,
            extraction_options=feat, device=pycolmap.Device.cpu,
        )

    # ---- Priors de GPS ----
    enu = gps_to_local_enu(read_all_gps(image_dir))
    n_priors = write_priors(database_path, enu)

    # ---- Matching (CPU) ----
    print(f"\n========== ETAPA 3/4: MATCHING ({matcher}, CPU) ==========")
    mo = pycolmap.FeatureMatchingOptions()
    mo.use_gpu = False
    mo.sift.max_ratio = 0.85
    with Heartbeat(f"matching {matcher}"):
        if matcher == "sequential":
            pycolmap.match_sequential(database_path=database_path, matching_options=mo,
                                      device=pycolmap.Device.cpu)
        else:
            pycolmap.match_exhaustive(database_path=database_path, matching_options=mo,
                                      device=pycolmap.Device.cpu)

    # ---- Mapping incremental ----
    print("\n========== ETAPA 4/4: RECONSTRUCCION INCREMENTAL (SfM) ==========")
    opts = pycolmap.IncrementalPipelineOptions()
    # intrínsecos del EXIF son aproximados => dejamos que el BA los refine
    opts.ba_refine_focal_length = True
    opts.ba_refine_principal_point = False
    opts.ba_refine_extra_params = True      # refina la distorsión radial
    opts.ba_use_gpu = False
    opts.min_model_size = 5
    if n_priors > 0:
        opts.use_prior_position = True
        opts.use_robust_loss_on_prior_position = True

    with Heartbeat("reconstruccion incremental"):
        recs = pycolmap.incremental_mapping(
            database_path=database_path, image_path=image_dir,
            output_path=sparse_dir, options=opts,
        )
    if not recs:
        sys.exit("El SfM no reconstruyó ningún modelo. Probá más fotos o "
                 "--matcher sequential.")

    best_id = max(recs, key=lambda k: recs[k].num_reg_images())
    rec = pycolmap.Reconstruction(sparse_dir / str(best_id))
    ply_path = sparse_dir / "points.ply"
    rec.export_PLY(str(ply_path))
    summary = (
        f"Reconstrucción detection (sparse)\n"
        f"  submodelos:           {len(recs)}\n"
        f"  imágenes registradas: {rec.num_reg_images()}\n"
        f"  puntos 3D:            {rec.num_points3D()}\n"
        f"  cámaras:              {rec.num_cameras()}\n"
        f"  nube:                 {ply_path}\n"
    )
    (workdir / "summary.txt").write_text(summary, encoding="utf-8")
    print("\n" + summary)
    print(f"Abrí la nube en MeshLab/CloudCompare: {ply_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--workdir", type=Path, default=DEFAULT_WORKDIR)
    ap.add_argument("--matcher", choices=["exhaustive", "sequential"],
                    default="exhaustive")
    ap.add_argument("--max-images", type=int, default=None,
                    help="Usar solo las primeras N fotos (secuencia contigua), para probar rápido")
    ap.add_argument("--no-strong-features", dest="strong_features",
                    action="store_false", default=True,
                    help="Features SIFT básicos (más rápido, menos robusto)")
    args = ap.parse_args()

    args.workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    image_dir = collect_images(args.input, args.max_images, args.workdir)
    run(image_dir, args.workdir, args.matcher, args.strong_features)
    print(f"\nTiempo total: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
