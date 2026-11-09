"""Empareja las fotos con sus máscaras y las separa por torre."""

from filecmp import cmp
from pathlib import Path

from tqdm import tqdm

from .convert_sam2yolo import MASK_EXTENSIONS

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def split_data(masks_dir: Path, images_dir: Path, split_towers: dict) -> dict:
    """Devuelve listas de registros con torre, foto y máscara por partición."""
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
