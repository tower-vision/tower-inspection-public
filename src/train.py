from pathlib import Path

from .models import BaseModel


def train_model(config: dict, model: BaseModel, device: str) -> Path:
    return model.train(config, device)
