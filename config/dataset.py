"""Configuración de la partición del dataset por torre."""

REVIEW_EXCLUDED_TOWERS = frozenset({"T03"})
EXCLUDED_TOWERS = REVIEW_EXCLUDED_TOWERS | {"T06"}

SPLIT_TOWERS = {
    "train": ["T01", "T04"],
    "val": ["T05"],
    "test": ["T02"],
}
