"""Funciones para distribuir registros de metadatos entre conjuntos de datos."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def split_data(
    metadata_path: str, split_towers: dict[str, list[str]]
) -> dict[str, list]:
    """
    Distribuye los registros JSONL según la torre a la que pertenecen.

    Conserva el orden del inventario y no filtra por estado de revisión. Si una torre
    aparece en varios grupos, usa el primero según el orden del diccionario.

    Args:
        metadata_path (str): Ruta al inventario JSONL; cada registro debe incluir
            tower_id.
        split_towers (dict[str, list[str]]): Torres asignadas a train, val y test. Las
            torres no incluidas se omiten.

    Returns:
        dict[str, list]: Registros de cada partición, con las claves train, val y test.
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
