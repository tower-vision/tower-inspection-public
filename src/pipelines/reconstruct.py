"""Coordinación del flujo de reconstrucción dispersa de fotografías originales."""

import json
import logging
from pathlib import Path
from typing import Any

import pycolmap
from tqdm import tqdm

from src.reconstruction.exif import exif_camera, read_gps, skip_equirectangular
from src.reconstruction.sfm import (
    align_to_gps,
    export_models,
    extract_features,
    incremental_mapping,
    match_features,
    quiet_colmap_logs,
)
from src.utils.images import prepare_images


def _write_json(path: Path, data: dict[str, Any]) -> None:
    """
    Guarda un inventario o resumen JSON legible en UTF-8.

    Args:
        path (Path): Archivo de destino cuyo directorio padre ya debe existir.
        data (dict[str, Any]): Contenido serializable a JSON, sin valores NaN ni
            infinitos.

    Returns:
        None: No devuelve ningún valor.
    """
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def reconstruct(
    image_dirs: list[Path | str],
    output_dir: Path | str,
    max_images: int | None = None,
    matcher: str = "exhaustive",
    max_image_size: int = 2400,
    max_num_features: int = 8192,
    num_threads: int = -1,
    sequential_overlap: int = 10,
    intrinsics: str = "auto",
    refine_focal_length: bool = True,
    refine_extra_params: bool = True,
    exclude_equirectangular: bool = False,
    spatial_max_neighbors: int = 40,
    spatial_max_distance: float = 60.0,
    gps_align: bool = False,
    gps_max_error: float = 5.0,
) -> Path:
    """
    Reconstruye una nube dispersa mediante SfM en CPU.

    Escribe enlaces a fotos, inventario, base COLMAP, submodelos, nube PLY y poses de
    cámaras. Sin gps_align el resultado tiene escala arbitraria; con gps_align queda en
    metros, alineado al GPS del dron.

    Args:
        image_dirs (list[Path | str]): Carpetas de fotos originales; las rutas relativas
            parten del directorio de ejecución.
        output_dir (Path | str): Carpeta nueva o vacía de resultados, fuera de las
            entradas.
        max_images (int | None): Máximo de fotos válidas tras deduplicar; None usa
            todas.
        matcher (str): exhaustive compara todos los pares; sequential usa el orden de
            nombres originales y requiere tomas ordenadas.
        max_image_size (int): Dimensión máxima en píxeles para la extracción de
            características.
        max_num_features (int): Máximo de características SIFT por imagen.
        num_threads (int): Número de hilos de COLMAP; -1 usa la selección automática.
        sequential_overlap (int): Número de imágenes vecinas a comparar en modo
            sequential.
        intrinsics (str): auto deja que COLMAP agrupe cámaras y lea la focal; exif
            crea una cámara por modelo, resolución y zoom con la focal calculada del
            EXIF de cada foto.
        refine_focal_length (bool): Si False, el bundle adjustment fija la focal
            inicial.
        refine_extra_params (bool): Si False, fija la distorsión radial inicial.
        exclude_equirectangular (bool): Excluye panoramas equirectangulares según su
            XMP, porque no siguen el modelo pinhole.
        spatial_max_neighbors (int): Vecinas por foto con matcher spatial.
        spatial_max_distance (float): Distancia máxima en metros entre fotos que se
            comparan con matcher spatial.
        gps_align (bool): Si True, alinea los submodelos al GPS del dron y deja la
            nube y las cámaras en metros, en un sistema local este-norte-arriba.
        gps_max_error (float): Error en metros tolerado por foto al alinear al GPS.

    Returns:
        Path: Ruta absoluta al summary.json con configuración, rutas y métricas.
    """
    if not isinstance(image_dirs, list) or not image_dirs:
        raise ValueError("image_dirs debe ser una lista no vacía de carpetas.")
    image_dirs = sorted({Path(folder).resolve() for folder in image_dirs})
    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(
            f"La salida debe ser una carpeta nueva o vacía: {output_dir}"
        )
    if any(output_dir.is_relative_to(folder) for folder in image_dirs):
        raise ValueError("La salida no puede estar dentro de una carpeta de entrada.")
    if intrinsics not in {"auto", "exif"}:
        raise ValueError("intrinsics debe ser auto o exif.")
    if matcher not in {"exhaustive", "sequential", "spatial"}:
        raise ValueError("matcher debe ser exhaustive, sequential o spatial.")
    for name, value in {
        "spatial_max_distance": spatial_max_distance,
        "gps_max_error": gps_max_error,
    }.items():
        if not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"{name} debe ser un número positivo.")
    for name, value in {
        "max_image_size": max_image_size,
        "max_num_features": max_num_features,
        "sequential_overlap": sequential_overlap,
        "spatial_max_neighbors": spatial_max_neighbors,
    }.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} debe ser un entero positivo.")
    if type(num_threads) is not int or (num_threads != -1 and num_threads < 1):
        raise ValueError("num_threads debe ser -1 o un entero positivo.")

    images_dir = output_dir / "images"
    database_path = output_dir / "database.db"
    sparse_dir = output_dir / "sparse"
    ply_path = output_dir / "points.ply"
    summary_path = output_dir / "summary.json"
    manifest_path = output_dir / "images.json"
    # La barra cuenta etapas, sin estimar el avance interno ni el tiempo restante.
    with quiet_colmap_logs(), tqdm(
        total=5,
        desc="Preparando entrada",
        unit="etapa",
        mininterval=1.0,
        bar_format="{desc} |{bar:15}| {n_fmt}/{total_fmt} etapas [{elapsed}]",
    ) as progress:
        manifest = prepare_images(
            image_dirs,
            images_dir,
            max_images,
            skip=skip_equirectangular if exclude_equirectangular else None,
        )
        _write_json(manifest_path, manifest)
        camera_groups = None
        if intrinsics == "exif":
            groups: dict[str, dict[str, Any]] = {}
            for photo in manifest["images"]:
                camera = exif_camera(Path(photo["source"]))
                group = groups.setdefault(
                    camera["key"], {**camera, "image_names": []}
                )
                group["image_names"].append(photo["name"])
            camera_groups = [groups[key] for key in sorted(groups)]
        summary = {
            "status": "prepared",
            "pycolmap_version": pycolmap.__version__,
            "config": {
                "image_dirs": [str(folder) for folder in image_dirs],
                "output_dir": str(output_dir),
                "max_images": max_images,
                "matcher": matcher,
                "max_image_size": max_image_size,
                "max_num_features": max_num_features,
                "num_threads": num_threads,
                "sequential_overlap": sequential_overlap,
                "spatial_max_neighbors": spatial_max_neighbors,
                "spatial_max_distance": spatial_max_distance,
                "gps_align": gps_align,
                "gps_max_error": gps_max_error,
            },
            "sfm": {
                "camera_mode": "AUTO" if intrinsics == "auto" else "EXIF_GROUPS",
                "camera_model": "SIMPLE_RADIAL",
                "intrinsics": intrinsics,
                "exclude_equirectangular": exclude_equirectangular,
                "exif_cameras": [
                    {
                        key: value
                        for key, value in group.items()
                        if key != "image_names"
                    }
                    | {"num_images": len(group["image_names"])}
                    for group in camera_groups or []
                ],
                "device": "cpu",
                "georeferenced": gps_align,
                "use_prior_position": False,
                "refine_focal_length": refine_focal_length,
                "refine_extra_params": refine_extra_params,
                "refine_principal_point": False,
                "min_model_size": 3,
                "random_seed": 0,
            },
            "input": {
                key: value for key, value in manifest.items() if key.startswith("num_")
            },
            "paths": {
                "images": str(images_dir),
                "manifest": str(manifest_path),
                "database": str(database_path),
                "sparse": str(sparse_dir),
                "ply": str(ply_path),
                "cameras": str(output_dir / "cameras.json"),
                "summary": str(summary_path),
            },
        }
        _write_json(summary_path, summary)
        progress.set_description_str("Extrayendo SIFT", refresh=False)
        progress.update(1)
        imported = extract_features(
            database_path,
            images_dir,
            max_image_size=max_image_size,
            max_num_features=max_num_features,
            num_threads=num_threads,
            camera_groups=camera_groups,
        )
        summary["database"] = imported
        expected = {image["name"]: image for image in manifest["images"]}
        actual = {image["name"]: image for image in imported["images"]}
        missing = sorted(expected.keys() - actual.keys())
        invalid = [
            name
            for name in sorted(expected.keys() & actual.keys())
            if (expected[name]["width"], expected[name]["height"])
            != (actual[name]["width"], actual[name]["height"])
            or not actual[name]["has_features"]
        ]
        if missing or invalid or actual.keys() - expected.keys():
            summary["status"] = "import_failed"
            summary["import_errors"] = {
                "missing_images": missing,
                "invalid_images": invalid,
                "unexpected_images": sorted(actual.keys() - expected.keys()),
            }
            _write_json(summary_path, summary)
            raise RuntimeError(
                f"COLMAP no importó correctamente todas las fotos. Ver {summary_path}"
            )
        summary["status"] = "features_extracted"
        _write_json(summary_path, summary)
        progress.set_description_str(f"Matching {matcher}", refresh=False)
        progress.update(1)
        match_features(
            database_path,
            matcher=matcher,
            num_threads=num_threads,
            sequential_overlap=sequential_overlap,
            spatial_max_neighbors=spatial_max_neighbors,
            spatial_max_distance=float(spatial_max_distance),
        )
        summary["status"] = "matched"
        _write_json(summary_path, summary)
        progress.set_description_str("Reconstruyendo", refresh=False)
        progress.update(1)
        models = incremental_mapping(
            database_path,
            images_dir,
            sparse_dir,
            num_threads=num_threads,
            refine_focal_length=refine_focal_length,
            refine_extra_params=refine_extra_params,
        )
        if not models:
            summary["status"] = "no_model"
            summary["reconstruction"] = {
                "num_submodels": 0,
                "num_registered_images": 0,
                "registered_percentage": 0.0,
            }
            _write_json(summary_path, summary)
            raise RuntimeError(
                f"COLMAP no reconstruyó ningún modelo. Ver {summary_path}"
            )
        progress.set_description_str("Exportando resultados", refresh=False)
        progress.update(1)
        if gps_align:
            gps = {
                photo["name"]: position
                for photo in manifest["images"]
                if (position := read_gps(Path(photo["source"]))) is not None
            }
            summary["gps_alignment"] = align_to_gps(models, gps, float(gps_max_error))
            if not any(m["aligned"] for m in summary["gps_alignment"]["models"]):
                logging.warning("Ningún submodelo pudo alinearse al GPS.")
        result = export_models(models, sparse_dir, ply_path, len(expected))
        summary["reconstruction"] = result
        summary["status"] = "completed"
        _write_json(summary_path, summary)
        if result["fragmented"]:
            logging.warning(
                "Reconstrucción fragmentada en %d submodelos; se conservaron todos.",
                result["num_submodels"],
            )
        progress.set_description_str("Reconstrucción completada", refresh=False)
        progress.update(1)
        return summary_path
