"""Configuración de la partición del dataset por torre."""

EXCLUDED_TOWERS = frozenset({"T03", "T06"})  # T03 es la torre monoposte.

SPLIT_TOWERS = {
    "train": ["T01", "T04"],
    "val": ["T05"],
    "test": ["T02"],
}
