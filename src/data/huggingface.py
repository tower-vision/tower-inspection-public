from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download


def download_dataset(
    repo_id: str,
    output_dir: Path,
    revision: str | None = None,
    include: list[str] | None = None,
) -> Path:
    """Descarga el dataset en output_dir, filtrando por include si se indica."""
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
