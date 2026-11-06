from pathlib import Path

import yaml


def load_config(config_path: Path) -> dict:
    """Lee un YAML y exige un diccionario con claves de texto."""
    with Path(config_path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or not all(isinstance(k, str) for k in config):
        raise ValueError(f"La configuración debe ser un diccionario: {config_path}")
    return config
