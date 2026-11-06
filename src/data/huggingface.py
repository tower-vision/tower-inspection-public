from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download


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
