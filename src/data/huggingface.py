from pathlib import Path, PurePosixPath

from huggingface_hub import HfApi, hf_hub_download, snapshot_download


def _segmentation_files(files: list[str]) -> list[str]:
    """Selecciona máscaras y una foto por máscara, prefiriendo detection."""
    extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
    masks = [
        PurePosixPath(name) for name in files
        if name.startswith("annotations/segmentation/masks/")
        and PurePosixPath(name).suffix.lower() in {".png", ".jpg", ".jpeg"}
    ]
    if not masks:
        raise ValueError("No hay máscaras en annotations/segmentation/masks/.")
    photos = [
        path for name in files
        if len((path := PurePosixPath(name)).parts) == 3
        and path.parts[1] in {"detection", "panoramic"}
        and path.suffix.lower() in extensions
    ]
    selected = {str(mask) for mask in masks}
    for mask in masks:
        candidates = [
            photo for photo in photos
            if photo.parts[0] == mask.parent.name
            and (photo.name == mask.stem or photo.stem == mask.stem)
        ]
        if not candidates:
            raise ValueError(f"No se encontró la foto de {mask}")
        photo = min(
            candidates, key=lambda p: (p.parent.name != "detection", str(p))
        )
        selected.add(str(photo))
    print(f"Descargando {len(masks)} máscaras y {len(selected) - len(masks)} fotos.")
    return sorted(selected)


def download_dataset(
    repo_id: str,
    output_dir: Path,
    revision: str | None = None,
    include: list[str] | None = None,
    segmentation_only: bool = False,
) -> Path:
    """Descarga el dataset completo, un filtro o solo máscaras y sus fotos."""
    if segmentation_only:
        if include is not None:
            raise ValueError("No se puede combinar segmentation_only con include.")
        api = HfApi()
        revision = api.dataset_info(repo_id, revision=revision).sha
        files = api.list_repo_files(repo_id, repo_type="dataset", revision=revision)
        include = _segmentation_files(files)
    local_dir = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=output_dir,
        revision=revision,
        allow_patterns=include,
    )
    return Path(local_dir)


def download_weights(
    repo_id: str,
    filename: str,
    revision: str | None = None,
) -> Path:
    """Descarga pesos de un repositorio de modelos y devuelve su ruta en caché."""
    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
    )
    return Path(local_path)


def upload_weights(
    folder: Path,
    repo_id: str,
    path_in_repo: str = "",
) -> str:
    """Sube el contenido de una carpeta a un repo de modelos, privado al crearlo.

    Usa HF_TOKEN o la sesión de `hf auth login`. Conserva las subcarpetas.
    """
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise ValueError(f"No existe la carpeta: {folder}")
    if not any(path.is_file() for path in folder.rglob("*")):
        raise ValueError(f"La carpeta no contiene archivos: {folder}")

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    commit = api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=folder,
        path_in_repo=path_in_repo,
        commit_message="Subir pesos y resultados de entrenamiento",
    )
    return commit.commit_url
