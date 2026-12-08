"""Configuración del detector de centros que comparten las vistas de la expo."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DETECTOR = "resnet18_t01_t04_100_real_100_edited"
DET_WEIGHTS = ROOT / "weights" / "center_detection" / DETECTOR / "best.pt"
# Umbral y radio usados con este checkpoint en 03_center_detection.ipynb.
DET_CONF = 0.81
MERGE_PX = 12
