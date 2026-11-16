"""Descargas selectivas para los notebooks, sin reemplazar archivos existentes."""

from fnmatch import fnmatchcase
from pathlib import Path

from huggingface_hub import HfApi

from src.data.huggingface import download_dataset, download_weights

DATA_REPO = "tower-vision/tower-data"
WEIGHTS_REPO = "tower-vision/tower-weights"


def load_notebook_annotations(root: Path, cfg: dict) -> dict:
    """Carga el inventario y aplica la revisión disponible para exploración.

    El inventario publicado ya está revisado. review_path permite aplicar
    explícitamente otra revisión cuando se indique en la configuración.
    """
    import warnings

    from src.cropping.labels import load_annotations

    root = Path(root)
    metadata = root / cfg["metadata_path"]
    ensure_dataset_files(root / "data", [metadata.relative_to(root / "data").as_posix()])
    review = root / cfg["review_path"] if cfg.get("review_path") else None
    if review is not None and not review.is_file():
        remote_name = review.relative_to(root).as_posix()
        api = HfApi()
        revision = api.dataset_info(DATA_REPO).sha
        files = api.list_repo_files(DATA_REPO, repo_type="dataset", revision=revision)
        if remote_name in files:
            download_dataset(DATA_REPO, root, revision=revision, include=[remote_name])
            if not review.is_file():
                raise FileNotFoundError(f"No se descargó la revisión: {review}")
        else:
            warnings.warn(
                f"No existe {review} y no está publicado en {DATA_REPO}. "
                "Se carga el inventario publicado, ya revisado, sin revisión externa.",
                UserWarning,
                stacklevel=2,
            )
            review = None
    return load_annotations(metadata, review)


def ensure_dataset_files(output_dir: Path, names) -> None:
    """Descarga únicamente las rutas remotas que todavía no existen localmente."""
    output_dir = Path(output_dir)
    missing = sorted({str(name) for name in names if not (output_dir / name).is_file()})
    if not missing:
        return
    download_dataset(DATA_REPO, output_dir, include=missing)
    absent = [name for name in missing if not (output_dir / name).is_file()]
    if absent:
        raise FileNotFoundError(f"Archivos no disponibles en {DATA_REPO}: {absent}")


def ensure_dataset_patterns(output_dir: Path, patterns: list[str]) -> None:
    """Enumera una selección remota y descarga solo sus archivos faltantes.

    Consulta el inventario remoto para detectar también carpetas parcialmente
    descargadas. Nunca usa la existencia de una carpeta como prueba de completitud.
    """
    api = HfApi()
    revision = api.dataset_info(DATA_REPO).sha
    files = api.list_repo_files(DATA_REPO, repo_type="dataset", revision=revision)
    selected = sorted(name for name in files if any(fnmatchcase(name, p) for p in patterns))
    if not selected:
        raise FileNotFoundError(f"No hay archivos en {DATA_REPO} para {patterns}")
    output_dir = Path(output_dir)
    missing = [name for name in selected if not (output_dir / name).is_file()]
    if missing:
        download_dataset(DATA_REPO, output_dir, revision=revision, include=missing)
    absent = [name for name in selected if not (output_dir / name).is_file()]
    if absent:
        raise FileNotFoundError(f"No se descargaron: {absent}")


def ensure_weights(output_dir: Path, names) -> None:
    """Descarga solamente los checkpoints solicitados que no existen."""
    output_dir = Path(output_dir)
    missing = sorted({str(name) for name in names if not (output_dir / name).is_file()})
    if missing:
        download_weights(WEIGHTS_REPO, output_dir, include=missing)
    absent = [name for name in missing if not (output_dir / name).is_file()]
    if absent:
        raise FileNotFoundError(f"Checkpoints no disponibles: {absent}")


def ensure_segmentation_images(root: Path, output_dir: Path) -> None:
    """Completa las imágenes YOLO faltantes sin reemplazar un dataset existente."""
    from shutil import copy2
    from tempfile import TemporaryDirectory

    from config.dataset import SPLIT_TOWERS
    from src.data.huggingface import _segmentation_files
    from src.pipelines.prepare_segmentation import prepare_segmentation
    from src.preprocessing.segmentation.split import split_data

    root, output_dir = Path(root), Path(output_dir)
    ensure_dataset_patterns(root / "data", ["annotations/segmentation/masks/*"])
    api = HfApi()
    files = api.list_repo_files(DATA_REPO, repo_type="dataset")
    photos = [name for name in _segmentation_files(files) if not name.startswith("annotations/")]
    ensure_dataset_files(root / "data/raw", photos)
    splits = split_data(root / "data/annotations/segmentation/masks", root / "data/raw", SPLIT_TOWERS)
    expected = [output_dir / "images" / split / f"{record['tower']}_{record['image'].name}"
                for split, records in splits.items() for record in records]
    if all(path.is_file() for path in expected):
        return
    # El exportador exige una salida vacía: completar por separado y copiar solo faltantes.
    with TemporaryDirectory() as temporary:
        prepared = Path(temporary) / "yolo_seg"
        prepare_segmentation(
            root / "data/annotations/segmentation/masks", root / "data/raw", prepared,
            image_mode="symlink",
        )
        for source in prepared.rglob("*"):
            target = output_dir / source.relative_to(prepared)
            if source.is_file() and not target.is_file() and source.name != "data.yaml":
                target.parent.mkdir(parents=True, exist_ok=True)
                copy2(source, target)
