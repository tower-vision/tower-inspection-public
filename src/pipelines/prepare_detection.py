from pathlib import Path

from config.dataset import SPLIT_TOWERS
from src.data.huggingface import download_dataset
from src.preprocessing.detection import export_yolo

ROOT = Path(__file__).resolve().parents[2]


def prepare_detection(
    metadata_path: Path,
    images_dir: Path,
    output_dir: Path,
    download: bool = False,
    repo_id: str = "tower-vision/tower-data",
    revision: str | None = None,
    review_path: Path | None = ROOT / "artifacts/boxes/metadata_review.json",
) -> Path:
    """
    Exporta las imágenes y sus anotaciones al formato YOLO.

    Distribuye las imágenes en train, val y test según las torres definidas
    en ``config/dataset.py``. La carpeta de salida debe ser nueva o estar vacía.
    Solo usa imágenes revisadas y conserva fotos completas. Para recortes usar
    prepare_crops_from_config. Si download es True descarga primero.

    Args:
        metadata_path (Path): Inventario local de imágenes y anotaciones en JSONL.
        images_dir (Path): Carpeta raíz de las imágenes originales.
        output_dir (Path): Carpeta nueva o vacía donde se crea el dataset YOLO.
        download (bool): Si se descarga el dataset antes de exportarlo.
        repo_id (str): Repositorio del dataset en Hugging Face.
        revision (str | None): Rama, etiqueta o commit del dataset a descargar.

    Returns:
        Path: Ruta absoluta al archivo de configuración ``data.yaml`` generado.
    """
    output_dir = Path(output_dir).resolve()
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise FileExistsError(
            f"La salida debe ser una carpeta nueva o vacía: {output_dir}"
        )

    if download:
        download_dataset(repo_id=repo_id, output_dir=images_dir, revision=revision)

    return export_yolo(
        metadata_path=str(metadata_path),
        images_dir=str(images_dir),
        split_towers=SPLIT_TOWERS,
        output_dir=str(output_dir),
        review_path=review_path,
    )
