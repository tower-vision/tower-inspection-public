from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

from huggingface_hub import HfApi, snapshot_download


def _segmentation_files(files: list[str]) -> list[str]:
    """
    Selecciona las máscaras de segmentación y una foto por máscara.

    Busca máscaras en annotations/segmentation/masks/<torre>/ y fotos en
    <torre>/detection/ o <torre>/panoramic/. Prefiere detection cuando hay varias
    coincidencias. Lanza ValueError si no hay máscaras o falta alguna foto.

    Args:
        files (list[str]): Rutas POSIX de todos los archivos del repositorio remoto.

    Returns:
        list[str]: Rutas ordenadas de las máscaras y sus fotos, sin duplicados.
    """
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
    """
    Descarga el dataset completo, archivos filtrados o máscaras con sus fotos.

    Usa HF_TOKEN o la sesión de hf auth login para acceder a repositorios privados. La
    descarga conserva archivos locales ajenos al filtro. En modo segmentación, fija el
    commit antes de listar y descargar los archivos.

    Args:
        repo_id (str): Identificador del repositorio de datasets en Hugging Face.
        output_dir (Path): Carpeta local donde se conserva la estructura del
            repositorio.
        revision (str | None): Rama, etiqueta o commit; None usa la revisión
            predeterminada.
        include (list[str] | None): Patrones de rutas remotas aceptados por
            allow_patterns; None descarga todo.
        segmentation_only (bool): Si es True, selecciona únicamente máscaras de
            segmentación y sus fotos. No se puede combinar con include.

    Returns:
        Path: Carpeta local devuelta por snapshot_download.
    """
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
    output_dir: Path,
    revision: str | None = None,
    include: list[str] | None = None,
) -> Path:
    """
    Descarga pesos .pt y conserva las subcarpetas del repositorio.

    Usa HF_TOKEN o la sesión de hf auth login. Solo descarga archivos con extensión .pt
    y lanza ValueError si ningún peso coincide con los filtros.

    Args:
        repo_id (str): Identificador del repositorio de modelos en Hugging Face.
        output_dir (Path): Carpeta de destino; expande el prefijo ~ del usuario.
        revision (str | None): Rama, etiqueta o commit; None usa la revisión
            predeterminada.
        include (list[str] | None): Patrones de rutas remotas. Si no se indican,
            selecciona todos los .pt, incluidos best.pt y last.pt.

    Returns:
        Path: Carpeta local que contiene los pesos descargados.
    """
    api = HfApi()
    revision = api.model_info(repo_id, revision=revision).sha
    files = api.list_repo_files(repo_id, repo_type="model", revision=revision)
    patterns = include or ["*.pt"]
    selected = [
        name for name in files
        if name.endswith(".pt")
        and any(fnmatchcase(name, pattern) for pattern in patterns)
    ]
    if not selected:
        raise ValueError("No se encontraron pesos .pt con los filtros indicados.")

    print(f"Descargando {len(selected)} archivos de pesos.")
    local_dir = snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        local_dir=Path(output_dir).expanduser(),
        revision=revision,
        allow_patterns=selected,
    )
    return Path(local_dir)


def upload_weights(
    folder: Path,
    repo_id: str,
    path_in_repo: str = "",
) -> str:
    """
    Sube una carpeta y sus subcarpetas a un repositorio de modelos.

    Usa HF_TOKEN o la sesión de hf auth login. Crea el repositorio como privado si no
    existe; conserva la visibilidad de uno existente.

    Args:
        folder (Path): Carpeta local existente y con al menos un archivo.
        repo_id (str): Identificador del repositorio de modelos de destino en Hugging
            Face.
        path_in_repo (str): Subcarpeta remota de destino; una cadena vacía usa la raíz.

    Returns:
        str: URL del commit que contiene los archivos subidos.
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
