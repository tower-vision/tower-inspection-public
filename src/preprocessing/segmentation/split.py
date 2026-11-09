"""Empareja las fotos con sus máscaras y las separa por torre."""

from filecmp import cmp
from pathlib import Path

from tqdm import tqdm

from .convert_sam2yolo import MASK_EXTENSIONS

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def split_data(masks_dir: Path, images_dir: Path, split_towers: dict) -> dict:
    """
    Empareja máscaras y fotos y las distribuye por torre.

    Empareja por nombre o stem, priorizando detection y luego panoramic. Rechaza fotos
    homónimas con contenido diferente, máscaras repetidas para una foto, fotos faltantes
    y particiones sin imágenes.

    Args:
        masks_dir (Path): Raíz de las máscaras organizadas en subcarpetas por torre.
        images_dir (Path): Raíz donde se buscan recursivamente las fotos de cada torre.
        split_towers (dict): Torres asignadas a cada partición; ninguna torre puede
            repetirse.

    Returns:
        dict: Listas de registros por partición; cada registro contiene tower (str),
            image (Path) y mask (Path).
    """
    masks_dir, images_dir = Path(masks_dir), Path(images_dir)
    towers = [tower for group in split_towers.values() for tower in group]
    if len(towers) != len(set(towers)):
        raise ValueError("Una torre no puede estar en más de una partición.")

    splits = {}
    for split, towers in split_towers.items():
        splits[split] = []
        for tower in towers:
            photos = sorted(
                (
                    p
                    for p in (images_dir / tower).rglob("*")
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                ),
                key=lambda p: (
                    {"detection": 0, "panoramic": 1}.get(p.parent.name, 2),
                    str(p),
                ),
            )
            seen = set()
            masks = sorted(
                p for p in (masks_dir / tower).glob("*")
                if p.is_file() and p.suffix.lower() in MASK_EXTENSIONS
            )
            for mask in tqdm(masks, desc=f"Emparejando {tower}", unit="imagen"):
                candidates = [
                    p for p in photos if p.name == mask.stem or p.stem == mask.stem
                ]
                if not candidates:
                    raise FileNotFoundError(f"No se encontró la foto de {mask}")
                photo = candidates[0]
                if any(not cmp(photo, p, shallow=False) for p in candidates[1:]):
                    raise ValueError(f"Hay fotos distintas para la máscara: {mask}")
                if photo.stem in seen:
                    raise ValueError(f"Varias máscaras para la misma foto: {mask}")
                seen.add(photo.stem)
                splits[split].append({"tower": tower, "image": photo, "mask": mask})
        if not splits[split]:
            raise ValueError(f"No hay imágenes en la partición {split}.")
    return splits
