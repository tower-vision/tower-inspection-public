"""Extracción, matching y reconstrucción incremental mediante pycolmap."""

from collections.abc import Iterator
from contextlib import contextmanager
import json
from pathlib import Path
from typing import Any

import numpy as np
import pycolmap


@contextmanager
def quiet_colmap_logs() -> Iterator[None]:
    """
    Oculta los mensajes INFO de COLMAP dentro de un contexto.

    Returns:
        AbstractContextManager[None]: Contexto que conserva avisos y errores y restaura
            el nivel de registro al salir.
    """
    previous_level = pycolmap.logging.minloglevel
    pycolmap.logging.minloglevel = 1
    try:
        yield
    finally:
        pycolmap.logging.minloglevel = previous_level


def extract_features(
    database_path: Path,
    images_dir: Path,
    max_image_size: int,
    max_num_features: int,
    num_threads: int,
    camera_groups: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Extrae SIFT en CPU y audita las imágenes y cámaras importadas.

    Usa el modelo SIMPLE_RADIAL. Sin camera_groups, COLMAP agrupa las cámaras en modo
    AUTO y toma la focal inicial del EXIF. Con camera_groups, crea una cámara por grupo
    con los parámetros indicados.

    Args:
        database_path (Path): Ruta a la base de datos de COLMAP donde se guardan las
            características.
        images_dir (Path): Carpeta de las imágenes que se importarán.
        max_image_size (int): Dimensión máxima en píxeles para extraer las
            características.
        max_num_features (int): Máximo de características SIFT por imagen.
        num_threads (int): Número de hilos; -1 usa la selección automática de COLMAP.
        camera_groups (list[dict[str, Any]] | None): Grupos con image_names y params
            [f, cx, cy, k]; entre todos deben cubrir cada imagen una sola vez.

    Returns:
        dict[str, Any]: Conteos y listas de cámaras e imágenes, con dimensiones,
            parámetros intrínsecos y disponibilidad de características.
    """
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "SIMPLE_RADIAL"
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.use_gpu = False
    extraction.max_image_size = max_image_size
    extraction.sift.max_num_features = max_num_features
    extraction.num_threads = num_threads
    if camera_groups is None:
        pycolmap.extract_features(
            database_path=database_path,
            image_path=images_dir,
            camera_mode=pycolmap.CameraMode.AUTO,
            reader_options=reader,
            extraction_options=extraction,
            device=pycolmap.Device.cpu,
        )
    for group in camera_groups or []:
        # Cada llamada en modo SINGLE crea una cámara nueva con los parámetros dados.
        reader.camera_params = ",".join(f"{value:.6f}" for value in group["params"])
        pycolmap.extract_features(
            database_path=database_path,
            image_path=images_dir,
            image_names=group["image_names"],
            camera_mode=pycolmap.CameraMode.SINGLE,
            reader_options=reader,
            extraction_options=extraction,
            device=pycolmap.Device.cpu,
        )
    with pycolmap.Database.open(database_path) as database:
        cameras = {camera.camera_id: camera for camera in database.read_all_cameras()}
        images = sorted(database.read_all_images(), key=lambda image: image.name)
        return {
            "num_imported_images": len(images),
            "num_cameras": len(cameras),
            "cameras": [
                {
                    "camera_id": camera.camera_id,
                    "model": camera.model_name,
                    "width": camera.width,
                    "height": camera.height,
                    "params": camera.params.tolist(),
                    "has_prior_focal_length": camera.has_prior_focal_length,
                    "num_images": sum(i.camera_id == camera.camera_id for i in images),
                }
                for camera in sorted(cameras.values(), key=lambda c: c.camera_id)
            ],
            "images": [
                {
                    "name": image.name,
                    "image_id": image.image_id,
                    "camera_id": image.camera_id,
                    "width": cameras[image.camera_id].width,
                    "height": cameras[image.camera_id].height,
                    "has_features": database.exists_keypoints(image.image_id)
                    and database.exists_descriptors(image.image_id),
                    "num_keypoints": database.num_keypoints_for_image(image.image_id),
                }
                for image in images
            ],
        }


def match_features(
    database_path: Path,
    matcher: str,
    num_threads: int,
    sequential_overlap: int,
    spatial_max_neighbors: int = 40,
    spatial_max_distance: float = 60.0,
) -> None:
    """
    Empareja características y verifica su geometría en CPU.

    Guarda las correspondencias en la base. Lanza ValueError para un matcher distinto de
    exhaustive, sequential o spatial, o si spatial no encuentra posiciones GPS.

    Args:
        database_path (Path): Base COLMAP que contiene imágenes y características SIFT.
        matcher (str): exhaustive compara todos los pares; sequential compara imágenes
            vecinas; spatial compara cada foto con las más cercanas según el GPS que
            COLMAP lee del EXIF al importar.
        num_threads (int): Número de hilos; -1 usa la selección automática de COLMAP.
        sequential_overlap (int): Número de vecinas a comparar en modo sequential, sin
            detección de bucles.
        spatial_max_neighbors (int): Máximo de vecinas por foto en modo spatial.
        spatial_max_distance (float): Distancia máxima en metros entre fotos que se
            comparan en modo spatial, incluida la altura.

    Returns:
        None: No devuelve ningún valor.
    """
    matching = pycolmap.FeatureMatchingOptions()
    matching.use_gpu = False
    matching.num_threads = num_threads
    if matcher == "exhaustive":
        pycolmap.match_exhaustive(
            database_path=database_path,
            matching_options=matching,
            device=pycolmap.Device.cpu,
        )
    elif matcher == "sequential":
        pairing = pycolmap.SequentialPairingOptions()
        pairing.overlap = sequential_overlap
        pairing.loop_detection = False
        pycolmap.match_sequential(
            database_path=database_path,
            matching_options=matching,
            pairing_options=pairing,
            device=pycolmap.Device.cpu,
        )
    elif matcher == "spatial":
        with pycolmap.Database.open(database_path) as database:
            if database.num_pose_priors() == 0:
                raise ValueError("Las fotos no tienen GPS: no se puede usar spatial.")
        pairing = pycolmap.SpatialPairingOptions()
        pairing.max_num_neighbors = spatial_max_neighbors
        pairing.max_distance = spatial_max_distance
        # El dron recorre la torre en altura: la distancia vertical también cuenta.
        pairing.ignore_z = False
        pycolmap.match_spatial(
            database_path=database_path,
            matching_options=matching,
            pairing_options=pairing,
            device=pycolmap.Device.cpu,
        )
    else:
        raise ValueError(f"Matcher desconocido: {matcher}")


def incremental_mapping(
    database_path: Path,
    images_dir: Path,
    sparse_dir: Path,
    num_threads: int,
    refine_focal_length: bool = True,
    refine_extra_params: bool = True,
) -> dict[int, pycolmap.Reconstruction]:
    """
    Reconstruye submodelos sin usar GPS, refinando o fijando focal y distorsión.

    Ejecuta en CPU, permite múltiples modelos y requiere al menos tres imágenes por
    modelo. Fija la semilla en 0 y conserva el punto principal.

    Args:
        database_path (Path): Base COLMAP con características y correspondencias
            verificadas.
        images_dir (Path): Carpeta de las imágenes que referencia la base.
        sparse_dir (Path): Carpeta donde se guardan los submodelos dispersos.
        num_threads (int): Número de hilos; -1 usa la selección automática de COLMAP.
        refine_focal_length (bool): Si False, el bundle adjustment conserva la focal
            inicial de cada cámara.
        refine_extra_params (bool): Si False, conserva la distorsión radial inicial.

    Returns:
        dict[int, pycolmap.Reconstruction]: Reconstrucciones indexadas por identificador
            de submodelo.
    """
    options = pycolmap.IncrementalPipelineOptions()
    options.multiple_models = True
    options.min_model_size = 3
    options.num_threads = num_threads
    options.random_seed = 0
    options.ba_use_gpu = False
    options.ba_refine_focal_length = refine_focal_length
    options.ba_refine_extra_params = refine_extra_params
    options.ba_refine_principal_point = False
    options.use_prior_position = False
    sparse_dir.mkdir(parents=True, exist_ok=True)
    return pycolmap.incremental_mapping(
        database_path=database_path,
        image_path=images_dir,
        output_path=sparse_dir,
        options=options,
    )


def align_to_gps(
    models: dict[int, pycolmap.Reconstruction],
    gps: dict[str, tuple[float, float, float]],
    max_error: float,
) -> dict[str, Any]:
    """
    Lleva cada submodelo a metros en un sistema local este-norte-arriba (ENU).

    El origen es la mediana de las posiciones GPS de todas las fotos. Estima por RANSAC
    la similitud entre centros de cámara y GPS y la aplica en el lugar. Un submodelo sin
    al menos tres fotos con GPS o sin solución conserva su escala arbitraria.

    Args:
        models (dict[int, pycolmap.Reconstruction]): Submodelos que se transforman.
        gps (dict[str, tuple[float, float, float]]): Latitud, longitud y altitud por
            nombre de imagen en la base.
        max_error (float): Distancia máxima en metros para contar una cámara como
            inlier; absorbe el error del GPS del dron.

    Returns:
        dict[str, Any]: Origen ENU y, por submodelo, escala aplicada, extensión del GPS
            en este, norte y arriba, y error entre centros alineados y GPS.
    """
    names = sorted(gps)
    lat_lon_alt = np.array([gps[name] for name in names])
    origin = np.median(lat_lon_alt, axis=0)
    enu = pycolmap.GPSTransform().ellipsoid_to_enu(lat_lon_alt, *origin)
    target = dict(zip(names, enu))
    ransac = pycolmap.RANSACOptions()
    ransac.max_error = max_error
    ransac.random_seed = 0
    results = []
    for model_id, model in sorted(models.items()):
        images = [model.image(i) for i in model.reg_image_ids()]
        common = sorted(image.name for image in images if image.name in target)
        sim3d = None
        if len(common) >= 3:
            sim3d = pycolmap.align_reconstruction_to_locations(
                model, common, np.array([target[n] for n in common]), 3, ransac
            )
        # Si las fotos forman casi una línea vertical, el giro alrededor de ella queda
        # mal determinado aunque el error sea bajo: la extensión permite detectarlo.
        extent = (
            np.ptp([target[n] for n in common], axis=0).round(2).tolist()
            if common
            else None
        )
        if sim3d is None:
            results.append(
                {"model_id": model_id, "aligned": False, "gps_extent_enu_m": extent}
            )
            continue
        model.transform(sim3d)
        errors = np.array(
            [
                np.linalg.norm(image.projection_center() - target[image.name])
                for image in images
                if image.name in target
            ]
        )
        results.append(
            {
                "model_id": model_id,
                "aligned": True,
                "num_gps_images": len(common),
                "gps_extent_enu_m": extent,
                "scale": float(sim3d.scale),
                "median_error_m": float(np.median(errors)),
                "max_error_m": float(errors.max()),
                "inliers_within_max_error": int((errors <= max_error).sum()),
            }
        )
    return {
        "frame": "ENU",
        "units": "m",
        "origin_lat_lon_alt": origin.tolist(),
        "max_error_m": max_error,
        "models": results,
    }


def camera_metadata(model: pycolmap.Reconstruction) -> dict[str, Any]:
    """
    Obtiene posiciones de cámaras y su dirección superior promedio.

    Lanza ValueError si el modelo no tiene cámaras registradas.

    Args:
        model (pycolmap.Reconstruction): Modelo SfM con imágenes registradas.

    Returns:
        dict[str, Any]: positions contiene centros de cámaras y up el promedio de sus
            ejes superiores, ambos en el sistema de COLMAP.
    """
    image_ids = sorted(model.reg_image_ids())
    if not image_ids:
        raise ValueError("El modelo no tiene posiciones de cámaras registradas.")
    positions = [model.image(i).projection_center().tolist() for i in image_ids]
    up = [0.0, 0.0, 0.0]
    for image_id in image_ids:
        rotation = model.image(image_id).cam_from_world().rotation.matrix()
        for axis in range(3):
            up[axis] -= float(rotation[1, axis]) / len(image_ids)
    return {"positions": positions, "up": up}


def export_models(
    models: dict[int, pycolmap.Reconstruction],
    sparse_dir: Path,
    ply_path: Path,
    num_input_images: int,
) -> dict[str, Any]:
    """
    Guarda los submodelos y exporta la nube principal con sus cámaras.

    Elige como principal el modelo con más imágenes registradas y, ante empate, el de
    menor identificador. Cuenta una sola vez las fotos compartidas por modelos.

    Args:
        models (dict[int, pycolmap.Reconstruction]): Submodelos reconstruidos; debe
            contener al menos uno.
        sparse_dir (Path): Carpeta de destino con una subcarpeta por identificador de
            modelo.
        ply_path (Path): Destino de la nube principal; cameras.json se guarda en la
            misma carpeta.
        num_input_images (int): Total positivo de imágenes de entrada usado para los
            porcentajes.

    Returns:
        dict[str, Any]: Resumen global y por submodelo, con conteos, cobertura,
            fragmentación e identificador principal.
    """
    summaries = []
    registered_names: set[str] = set()
    for model_id, model in sorted(models.items()):
        model_dir = sparse_dir / str(model_id)
        model_dir.mkdir(parents=True, exist_ok=True)
        model.write(model_dir)
        names = sorted(model.image(i).name for i in model.reg_image_ids())
        registered_names.update(names)
        summaries.append(
            {
                "model_id": model_id,
                "path": str(model_dir),
                "num_cameras": model.num_cameras(),
                "num_registered_images": len(names),
                "registered_percentage": 100 * len(names) / num_input_images,
                "registered_images": names,
                "num_points3D": model.num_points3D(),
                "mean_reprojection_error": model.compute_mean_reprojection_error(),
                "mean_track_length": model.compute_mean_track_length(),
            }
        )
    best_id = max(models, key=lambda i: (models[i].num_reg_images(), -i))
    models[best_id].export_PLY(ply_path)
    ply_path.with_name("cameras.json").write_text(
        json.dumps(camera_metadata(models[best_id]), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return {
        "num_submodels": len(models),
        "fragmented": len(models) > 1,
        # Una foto puede aparecer en más de un submodelo: se cuenta una sola vez.
        "num_registered_images": len(registered_names),
        "registered_percentage": 100 * len(registered_names) / num_input_images,
        "main_model_id": best_id,
        "models": summaries,
    }


def tower_frame(model: pycolmap.Reconstruction) -> np.ndarray:
    """
    Calcula la transformación del sistema de COLMAP al sistema de la torre.

    Estima la vertical promediando el eje superior de las cámaras, suponiendo poco
    rolido del dron. Centra x e y en la mediana de sus posiciones; conserva la escala
    arbitraria y la referencia de altura de la reconstrucción.

    Args:
        model (pycolmap.Reconstruction): Modelo con posiciones y orientaciones de
            cámaras registradas.

    Returns:
        np.ndarray: Matriz homogénea 4x4 con z vertical y origen horizontal centrado en
            las cámaras.
    """
    meta = camera_metadata(model)
    up = np.array(meta["up"]) / np.linalg.norm(meta["up"])
    x_axis = np.cross([0, 1, 0], up)
    x_axis /= np.linalg.norm(x_axis)
    rotation = np.stack([x_axis, np.cross(up, x_axis), up])
    centers = np.array(meta["positions"]) @ rotation.T
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:2, 3] = -np.median(centers[:, :2], axis=0)
    return transform
