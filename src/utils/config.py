from pathlib import Path

import yaml


def load_config(config_path: Path) -> dict:
    """
    Lee un archivo YAML y valida que contenga un diccionario.

    Lanza ValueError si el contenido no es un diccionario o alguna clave no es texto.

    Args:
        config_path (Path): Ruta al archivo YAML de configuración en UTF-8.

    Returns:
        dict: Configuración leída con claves de texto.
    """
    with Path(config_path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or not all(isinstance(k, str) for k in config):
        raise ValueError(f"La configuración debe ser un diccionario: {config_path}")
    return config


REFERENCE_CHECKPOINT = "center_detection/entrenamientos_patru/resnet18_sinteticas_300/best.pt"


def center_voting_checkpoint(root: Path, weights: Path | None = None) -> Path:
    """Resuelve un checkpoint explícito o el de referencia publicado en weights/."""
    if weights is None:
        weights = root / "weights" / REFERENCE_CHECKPOINT
    if not weights.is_file():
        raise FileNotFoundError(
            f"Falta el checkpoint {weights}. Descargalo con "
            f'scripts/download/download_weights.py --include "{REFERENCE_CHECKPOINT}" '
            "o indicá un checkpoint local."
        )
    return weights
