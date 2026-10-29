from pathlib import Path

from .models import BaseDetector

def train_detector(config: dict, model: BaseDetector, device: str) -> Path:
    return model.train(config, device)
    