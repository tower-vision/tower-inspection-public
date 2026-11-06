# -*- coding: utf-8 -*-
"""Reconstrucción 3D combinando PANORAMA + DETECTION en un solo modelo.

Idea: cada aporta lo que al otro le falta.
- Panorama: cobertura 360° densa desde cada posición → da el "envoltorio" de la
  torre alrededor (lo que a detection le falta: solo cubre una cara).
- Detection: perspectivas con base/paralaje real y mucha textura → da el detalle.

Ambos se georreferencian con el GPS del EXIF (mismo origen ENU), así se alinean
aunque el matching visual entre vistas de panorama y fotos de detection sea
parcial. Se usan dos cámaras (intrínsecos distintos) con camera_mode AUTO:
- vistas de panorama: sin EXIF → focal = default_focal_length_factor * lado
  (para FOV 90°, factor 0.5). PINHOLE aproximado, refinado por el BA.
- fotos de detection: focal del EXIF (modelo SIMPLE_RADIAL).

Matching por GPS (spatial) por default: barato y empareja cada foto con sus
vecinas de posición → justo donde panorama y detection se solapan.

Uso:
    python src/reconstruction/combined_sfm.py --max-panos 60 --yaw-steps 4
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pycolmap  # noqa: E402
from COLMAP import (  # noqa: E402
    REPO, read_gps, gps_to_local_enu, view_angles, convert_panoramas, Heartbeat,
)

DEFAULT_PANOS = REPO / "data" / "raw" / "T02" / "panoramic"
DEFAULT_DET = REPO / "data" / "raw" / "T02" / "detection"
DEFAULT_WORKDIR = REPO / "artifacts" / "combined_T02"


def _unique_jpgs(folder):
    """.JPG/.jpg sin duplicar en FS case-insensitive (Windows)."""
    seen, out = set(), []
    for p in sorted(list(folder.glob("*.JPG")) + list(folder.glob("*.jpg"))):
        k = str(p).lower()
        if k not in seen:
            seen.add(k)
            out.append(p)
    return out


def build_image_set(panos_dir, det_dir, images_dir, *, out_size, fov, max_panos,
                    yaw_steps, up_ring, up_pitch):
    """Panorama -> images_dir/pano (vistas), detection -> images_dir/det.
    Dos subcarpetas => dos cámaras con camera_mode PER_FOLDER.
    Devuelve el dict de GPS combinado {stem: (lat,lon,alt)}."""
    if images_dir.exists():
        shutil.rmtree(images_dir)
    pano_dir = images_dir / "pano"
    det_out = images_dir / "det"
    pano_dir.mkdir(parents=True, exist_ok=True)
    det_out.mkdir(parents=True, exist_ok=True)

    angles = view_angles(yaw_steps, up_ring, up_pitch)
    # convert_panoramas escribe las vistas y devuelve (focal_px, gps_panos)
    _, gps_panos = convert_panoramas(panos_dir, pano_dir, out_size=out_size,
                                     fov_deg=fov, max_panos=max_panos, angles=angles)
    n_pano_views = len(_unique_jpgs(pano_dir))

    dets = _unique_jpgs(det_dir)
    gps = dict(gps_panos)
    for p in dets:
        shutil.copy2(p, det_out / p.name)
        c = read_gps(p)
        if c is not None:
            gps[p.stem] = c
    print(f"[ETAPA 1/4] set combinado: {n_pano_views} vistas de panorama "
          f"+ {len(dets)} detection = {n_pano_views + len(dets)} imágenes")
    return gps


def _img_key(name):
    base = Path(name).name  # saca el prefijo pano/ o det/
    return base.split("__")[0] if "__" in base else Path(base).stem


def build_match_list(database_path, enu, workdir, k):
    """Construye la lista de pares vecinos por GPS (cada imagen con sus k más
    cercanas en ENU) y la escribe a un archivo para match_image_pairs.

    Reemplaza al matching 'spatial' por priors (roto en este pycolmap): acá el
    emparejamiento por cercanía GPS lo hacemos nosotros. Devuelve (ruta, n_pares).
    """
    db = pycolmap.Database.open(str(database_path))
    names, pos = [], []
    for img in db.read_all_images():
        p = enu.get(_img_key(img.name))
        if p is not None:
            names.append(img.name)
            pos.append(p)
    db.close()
    if len(names) < 2:
        return None, 0
    P = np.asarray(pos, dtype=float)
    pairs = set()
    for i in range(len(P)):
        d = np.linalg.norm(P - P[i], axis=1)
        nn = np.argsort(d)[1:k + 1]  # excluye a sí misma
        for j in nn:
            a, b = (i, int(j)) if i < j else (int(j), i)
            if a != b:
                pairs.add((a, b))
    list_path = workdir / "match_list.txt"
    with open(list_path, "w", encoding="utf-8") as f:
        for a, b in sorted(pairs):
            f.write(f"{names[a]} {names[b]}\n")
    return list_path, len(pairs)


def run(images_dir, workdir, *, out_size, matcher, max_neighbors, gps, strong_features):
    database_path = workdir / "database.db"
    sparse_dir = workdir / "sparse"
    if database_path.exists():
        database_path.unlink()
    if sparse_dir.exists():
        shutil.rmtree(sparse_dir)
    sparse_dir.mkdir(parents=True, exist_ok=True)

    # ---- Features: una pasada, DOS cámaras por AUTO (dims distintas) ----
    print("\n========== ETAPA 2/4: EXTRACCION DE FEATURES (SIFT, CPU) ==========")
    reader = pycolmap.ImageReaderOptions()
    # focal para las vistas de panorama sin EXIF (FOV 90° => 0.5*lado);
    # las detection traen focal en el EXIF y la usan igual.
    reader.default_focal_length_factor = 0.5
    feat = pycolmap.FeatureExtractionOptions()
    feat.use_gpu = False
    feat.max_image_size = 3200
    feat.sift.max_num_features = 8192
    if strong_features:
        feat.sift.estimate_affine_shape = True
        feat.sift.domain_size_pooling = True
    with Heartbeat("extrayendo features"):
        pycolmap.extract_features(
            database_path=database_path, image_path=images_dir,
            camera_mode=pycolmap.CameraMode.PER_FOLDER, reader_options=reader,
            extraction_options=feat, device=pycolmap.Device.cpu,
        )

    # ---- Matching ----
    enu = gps_to_local_enu(gps)
    mo = pycolmap.FeatureMatchingOptions()
    mo.use_gpu = False
    mo.sift.max_ratio = 0.9  # permisivo: panorama<->detection es difícil
    if matcher == "spatial":
        list_path, n_pairs = build_match_list(database_path, enu, workdir, max_neighbors)
        if list_path is None:
            print("   (aviso) sin GPS => uso exhaustive")
            matcher = "exhaustive"
        else:
            print(f"\n========== ETAPA 3/4: MATCHING (GPS, {n_pairs} pares, CPU) ==========")
            pair = pycolmap.ImportedPairingOptions()
            pair.match_list_path = str(list_path)
            with Heartbeat("matching por GPS"):
                pycolmap.match_image_pairs(database_path=database_path,
                                           matching_options=mo, pairing_options=pair,
                                           device=pycolmap.Device.cpu)
    if matcher == "exhaustive":
        print("\n========== ETAPA 3/4: MATCHING (exhaustive, CPU) ==========")
        with Heartbeat("matching exhaustive"):
            pycolmap.match_exhaustive(database_path=database_path, matching_options=mo,
                                      device=pycolmap.Device.cpu)

    # ---- Mapping ----
    print("\n========== ETAPA 4/4: RECONSTRUCCION INCREMENTAL (SfM) ==========")
    opts = pycolmap.IncrementalPipelineOptions()
    opts.ba_refine_focal_length = True      # intrínsecos aprox => refinar
    opts.ba_refine_principal_point = False
    opts.ba_refine_extra_params = True
    opts.ba_use_gpu = False
    opts.min_model_size = 5
    with Heartbeat("reconstruccion incremental"):
        recs = pycolmap.incremental_mapping(
            database_path=database_path, image_path=images_dir,
            output_path=sparse_dir, options=opts,
        )
    if not recs:
        sys.exit("El SfM no reconstruyó ningún modelo.")

    best_id = max(recs, key=lambda k: recs[k].num_reg_images())
    rec = pycolmap.Reconstruction(sparse_dir / str(best_id))
    ply_path = sparse_dir / "points.ply"
    rec.export_PLY(str(ply_path))
    # desglose panorama vs detection entre las registradas
    n_pano = sum(1 for img in rec.images.values() if "__" in img.name)
    n_det = rec.num_reg_images() - n_pano
    summary = (
        f"Reconstrucción combinada T02 (sparse)\n"
        f"  submodelos:           {len(recs)}\n"
        f"  imágenes registradas: {rec.num_reg_images()} "
        f"(panorama {n_pano} / detection {n_det})\n"
        f"  puntos 3D:            {rec.num_points3D()}\n"
        f"  cámaras:              {rec.num_cameras()}\n"
        f"  nube:                 {ply_path}\n"
    )
    (workdir / "summary.txt").write_text(summary, encoding="utf-8")
    print("\n" + summary)
    print(f"Abrí la nube en MeshLab/CloudCompare: {ply_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panos", type=Path, default=DEFAULT_PANOS)
    ap.add_argument("--det", type=Path, default=DEFAULT_DET)
    ap.add_argument("--workdir", type=Path, default=DEFAULT_WORKDIR)
    ap.add_argument("--max-panos", type=int, default=60,
                    help="Cuántos panoramas usar para el envoltorio 360°")
    ap.add_argument("--yaw-steps", type=int, default=4,
                    help="Vistas horizontales por panorama (con up-ring = x2)")
    ap.add_argument("--no-up-ring", dest="up_ring", action="store_false", default=True)
    ap.add_argument("--up-pitch", type=float, default=30.0)
    ap.add_argument("--out-size", type=int, default=1280)
    ap.add_argument("--fov", type=float, default=90.0)
    ap.add_argument("--matcher", choices=["spatial", "exhaustive"], default="spatial")
    ap.add_argument("--max-neighbors", type=int, default=40)
    ap.add_argument("--no-strong-features", dest="strong_features",
                    action="store_false", default=True)
    args = ap.parse_args()

    args.workdir.mkdir(parents=True, exist_ok=True)
    images_dir = args.workdir / "images"
    t0 = time.time()
    gps = build_image_set(
        args.panos, args.det, images_dir, out_size=args.out_size, fov=args.fov,
        max_panos=args.max_panos, yaw_steps=args.yaw_steps, up_ring=args.up_ring,
        up_pitch=args.up_pitch,
    )
    run(images_dir, args.workdir, out_size=args.out_size, matcher=args.matcher,
        max_neighbors=args.max_neighbors, gps=gps, strong_features=args.strong_features)
    print(f"\nTiempo total: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
