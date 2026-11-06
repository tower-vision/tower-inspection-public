"""Extracción, matching y reconstrucción incremental mediante pycolmap."""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pycolmap


@contextmanager
def quiet_colmap_logs() -> Iterator[None]:
    """Oculta INFO de COLMAP durante la corrida y conserva avisos y errores."""
    previous_level = pycolmap.logging.minloglevel
    pycolmap.logging.minloglevel = 1
    try:
        yield
    finally:
        pycolmap.logging.minloglevel = previous_level


def extract_features(
    database_path: Path,
    images_dir: Path,
    *,
    max_image_size: int,
    max_num_features: int,
    num_threads: int,
) -> dict[str, Any]:
    """Extrae SIFT en CPU y audita las imágenes y cámaras importadas con AUTO."""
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
    database_path: Path, *, matcher: str, num_threads: int, sequential_overlap: int
) -> None:
    """Empareja y verifica geometría en CPU con un matcher nativo de COLMAP."""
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
    database_path: Path, images_dir: Path, sparse_dir: Path, *, num_threads: int
) -> dict[int, pycolmap.Reconstruction]:
    """Reconstruye todos los submodelos y refina focal y distorsión sin usar GPS."""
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


def export_models(
    models: dict[int, pycolmap.Reconstruction],
    sparse_dir: Path,
    ply_path: Path,
    num_input_images: int,
) -> dict[str, Any]:
    """Conserva los submodelos y exporta a PLY el de más imágenes registradas."""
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
    return {
        "num_submodels": len(models),
        "fragmented": len(models) > 1,
        # Una foto puede aparecer en más de un submodelo: se cuenta una sola vez.
        "num_registered_images": len(registered_names),
        "registered_percentage": 100 * len(registered_names) / num_input_images,
        "main_model_id": best_id,
        "models": summaries,
    }
