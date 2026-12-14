"""Configuración de la partición del dataset por torre."""

from pathlib import Path

CENTER_ANNOTATIONS = Path(__file__).resolve().parents[1] / "data/annotations/center_detection"
CENTER_METADATA = CENTER_ANNOTATIONS / "originals/metadata_center.jsonl"
CENTER_SYNTHETIC_METADATA = CENTER_ANNOTATIONS / "synthetic/metadata_center.jsonl"

REVIEW_EXCLUDED_TOWERS = frozenset({"T03"})
EXCLUDED_TOWERS = REVIEW_EXCLUDED_TOWERS | {"T06"}

SPLIT_TOWERS = {
    "train": ["T01", "T04"],
    "val": ["T05"],
    "test": ["T02"],
}
