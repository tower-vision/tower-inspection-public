"""Modelos finales y parámetros compartidos por las dos vistas de la demo."""

from pathlib import Path

from src.utils.config import REFERENCE_CHECKPOINT, load_config

ROOT = Path(__file__).resolve().parents[2]
DET_WEIGHTS = ROOT / "weights" / REFERENCE_CHECKPOINT
DETECTOR = DET_WEIGHTS.parent.name
# Mismo protocolo que notebooks/06_fusion.ipynb.
_PARAMS = load_config(ROOT / "config/center_detection/base.yaml")
DET_CONF = _PARAMS["val_confidence"]
MERGE_PX = _PARAMS["val_merge_radius"]
FUS_EPS = 0.02

SEG_WEIGHTS = ROOT / "weights/segmentation/train_val/yolo26m_trainval_search_winner/last.pt"
SEG_IMGSZ = 1056
SEG_CONF = 0.10
