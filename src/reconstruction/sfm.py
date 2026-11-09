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
) -> dict[str, Any]:
    """
    Extrae SIFT en CPU y audita las imágenes y cámaras importadas.

    Usa el modo de cámaras AUTO y el modelo SIMPLE_RADIAL.

    Args:
        database_path (Path): Ruta a la base de datos de COLMAP donde se guardan las
            características.
        images_dir (Path): Carpeta de las imágenes que se importarán.
        max_image_size (int): Dimensión máxima en píxeles para extraer las
            características.
        max_num_features (int): Máximo de características SIFT por imagen.
        num_threads (int): Número de hilos; -1 usa la selección automática de COLMAP.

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
    pycolmap.extract_features(
        database_path=database_path,
        image_path=images_dir,
        camera_mode=pycolmap.CameraMode.AUTO,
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
    database_path: Path, matcher: str, num_threads: int, sequential_overlap: int
) -> None:
    """
    Empareja características y verifica su geometría en CPU.

    Guarda las correspondencias en la base. Lanza ValueError para un matcher distinto de
    exhaustive o sequential.

    Args:
        database_path (Path): Base COLMAP que contiene imágenes y características SIFT.
        matcher (str): exhaustive compara todos los pares; sequential compara imágenes
            vecinas.
        num_threads (int): Número de hilos; -1 usa la selección automática de COLMAP.
        sequential_overlap (int): Número de vecinas a comparar en modo sequential, sin
            detección de bucles.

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
    else:
        raise ValueError(f"Matcher desconocido: {matcher}")


def incremental_mapping(
    database_path: Path, images_dir: Path, sparse_dir: Path, num_threads: int
) -> dict[int, pycolmap.Reconstruction]:
    """
    Reconstruye submodelos y refina focal y distorsión sin usar GPS.

    Ejecuta en CPU, permite múltiples modelos y requiere al menos tres imágenes por
    modelo. Fija la semilla en 0 y conserva el punto principal.

    Args:
        database_path (Path): Base COLMAP con características y correspondencias
            verificadas.
        images_dir (Path): Carpeta de las imágenes que referencia la base.
        sparse_dir (Path): Carpeta donde se guardan los submodelos dispersos.
        num_threads (int): Número de hilos; -1 usa la selección automática de COLMAP.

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
    options.ba_refine_focal_length = True
    options.ba_refine_extra_params = True
    options.ba_refine_principal_point = False
    options.use_prior_position = False
    sparse_dir.mkdir(parents=True, exist_ok=True)
    return pycolmap.incremental_mapping(
        database_path=database_path,
        image_path=images_dir,
        output_path=sparse_dir,
        options=options,
    )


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
