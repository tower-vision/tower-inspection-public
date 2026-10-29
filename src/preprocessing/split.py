"""Funciones para distribuir registros de metadatos entre conjuntos de datos."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def split_data(
    metadata_path: str, split_towers: dict[str, list[str]]
) -> dict[str, list]:
    """Lee registros JSONL e intenta distribuirlos según la torre a la que pertenecen.

    Actualmente, la función reemplaza la asignación recibida por listas vacías,
    por lo que no encuentra torres coincidentes y devuelve los tres conjuntos
    vacíos.

    Args:
        metadata_path (str): Ruta al archivo JSONL con los metadatos. Cada
            registro debe contener una clave ``tower_id``.
        split_towers (dict[str, list[str]]): Asignación de nombres de conjuntos
            a listas de identificadores de torres. La implementación actual la
            reemplaza antes de usarla.

    Returns:
        dict[str, list]: Diccionario con las claves ``train``, ``val`` y
            ``test``, cada una asociada a una lista de registros vacía.
    """
    with Path(metadata_path).open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]

    split_records = {"train": [], "val": [], "test": []}

    for file in records:
        tower_id = file["tower_id"]

        found = False
        for split_set, towers in split_towers.items():
            if tower_id in towers:
                found = True
                break

        if found is False:
            continue

        split_records[split_set].append(file)

    return split_records
