import hashlib
from datetime import UTC, datetime
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath
from shutil import move

from huggingface_hub import HfApi, snapshot_download

from .segmentation import validate_bundle


def _sync_segmentation_bundle(output_dir: Path) -> None:
    """Aparta versiones obsoletas solo después de verificar el bundle completo."""
    bundle = output_dir / "annotations/segmentation"
    expected = validate_bundle(bundle)
    if expected is None:
        return
    stale = [
        path
        for directory in ("masks", "labels")
        for path in (bundle / directory).glob("*/*")
        if path.is_file()
        and path.relative_to(bundle) not in expected
        and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".txt"}
    ]
    if not stale:
        return
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    backup = output_dir / ".segmentation_backups" / timestamp
    for path in stale:
        destination = backup / path.relative_to(bundle)
        destination.parent.mkdir(parents=True, exist_ok=True)
        move(str(path), destination)
    print(f"Apartados {len(stale)} archivos de versiones anteriores en {backup}")


def _segmentation_files(files: list[str]) -> list[str]:
    """
    Selecciona máscaras, etiquetas, manifiesto y una foto por máscara.

    Busca máscaras en annotations/segmentation/masks/<torre>/ y fotos en
    <torre>/detection/ o <torre>/panoramic/. Prefiere detection cuando hay varias
    coincidencias. Lanza ValueError si no hay máscaras o falta alguna foto.

    Args:
        files (list[str]): Rutas POSIX de todos los archivos del repositorio remoto.

    Returns:
        list[str]: Rutas ordenadas del bundle y sus fotos, sin duplicados.
    """
    extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
    masks = [
        PurePosixPath(name)
        for name in files
        if name.startswith("annotations/segmentation/masks/")
        and PurePosixPath(name).suffix.lower() in {".png", ".jpg", ".jpeg"}
    ]
    if not masks:
        raise ValueError("No hay máscaras en annotations/segmentation/masks/.")
    photos = [
        path
        for name in files
        if len((path := PurePosixPath(name)).parts) == 3
        and path.parts[1] in {"detection", "panoramic"}
        and path.suffix.lower() in extensions
    ]
    selected = {str(mask) for mask in masks}
    for mask in masks:
        candidates = [
            photo
            for photo in photos
            if photo.parts[0] == mask.parent.name
            and (photo.name == mask.stem or photo.stem == mask.stem)
        ]
        if not candidates:
            raise ValueError(f"No se encontró la foto de {mask}")
        photo = min(candidates, key=lambda p: (p.parent.name != "detection", str(p)))
        selected.add(str(photo))
    photo_count = len(selected) - len(masks)
    selected.update(
        name
        for name in files
        if name == "annotations/segmentation/manifest.json"
        or name.startswith("annotations/segmentation/labels/")
    )
    print(f"Descargando {len(masks)} máscaras y {photo_count} fotos con sus etiquetas.")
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
    descarga conserva archivos locales ajenos al filtro. Fija el commit antes de
    descargar. En descargas completas o de segmentación valida el bundle y aparta
    máscaras y etiquetas obsoletas en .segmentation_backups/.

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
    if segmentation_only and include is not None:
        raise ValueError("No se puede combinar segmentation_only con include.")
    api = HfApi()
    revision = api.dataset_info(repo_id, revision=revision).sha
    if segmentation_only:
        files = api.list_repo_files(repo_id, repo_type="dataset", revision=revision)
        include = _segmentation_files(files)
    local_dir = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=output_dir,
        revision=revision,
        allow_patterns=include,
    )
    if segmentation_only or include is None:
        _sync_segmentation_bundle(Path(local_dir))
    return Path(local_dir)


def _local_weight_matches(path: Path, remote) -> bool:
    """Comprueba tamaño y hash contra los metadatos de la revisión remota."""
    if not path.is_file() or path.stat().st_size != remote.size:
        return False
    if remote.lfs:
        digest = hashlib.sha256()
        expected = remote.lfs.sha256
    else:
        digest = hashlib.sha1()
        digest.update(b"blob " + str(remote.size).encode() + b"\0")
        expected = remote.blob_id
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected


def download_weights(
    repo_id: str,
    output_dir: Path,
    revision: str | None = None,
    include: list[str] | None = None,
) -> Path:
    """
    Descarga pesos .pt y .pth y conserva las subcarpetas del repositorio.

    Usa HF_TOKEN o la sesión de hf auth login. Un patrón terminado en best.pt también
    selecciona checkpoint_best_total.pth de RF-DETR con el mismo prefijo de ruta.
    Conserva los nombres originales y lanza ValueError si ningún peso coincide.
    Omite los archivos locales cuyo tamaño y hash coinciden con la revisión remota;
    descarga solamente los faltantes, incompletos o distintos.

    Args:
        repo_id (str): Identificador del repositorio de modelos en Hugging Face.
        output_dir (Path): Carpeta de destino; expande el prefijo ~ del usuario.
        revision (str | None): Rama, etiqueta o commit; None usa la revisión
            predeterminada.
        include (list[str] | None): Patrones de rutas remotas. Si no se indican,
            selecciona todos los .pt y .pth.

    Returns:
        Path: Carpeta local que contiene los pesos descargados.
    """
    api = HfApi()
    revision = api.model_info(repo_id, revision=revision).sha
    files = api.list_repo_files(repo_id, repo_type="model", revision=revision)
    patterns = list(include) if include else ["*.pt", "*.pth"]
    patterns += [
        pattern.removesuffix("best.pt") + "checkpoint_best_total.pth"
        for pattern in patterns
        if pattern == "best.pt" or pattern.endswith("/best.pt")
    ]
    selected = [
        name
        for name in files
        if name.endswith((".pt", ".pth"))
        and any(fnmatchcase(name, pattern) for pattern in patterns)
    ]
    if not selected:
        raise ValueError(
            "No se encontraron pesos .pt o .pth con los filtros indicados."
        )

    output_dir = Path(output_dir).expanduser()
    existing = [name for name in selected if (output_dir / name).is_file()]
    verified = set()
    if existing:
        for remote in api.get_paths_info(
            repo_id, paths=existing, repo_type="model", revision=revision
        ):
            if _local_weight_matches(output_dir / remote.path, remote):
                verified.add(remote.path)
    pending = [name for name in selected if name not in verified]
    if not pending:
        print(
            f"Pesos ya descargados y verificados: {len(selected)}. No hay descargas pendientes."
        )
        return output_dir

    print(
        f"Descargando {len(pending)} archivos de pesos; {len(verified)} ya verificados."
    )
    local_dir = snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        local_dir=output_dir,
        revision=revision,
        allow_patterns=pending,
        force_download=bool(set(existing) - verified),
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
