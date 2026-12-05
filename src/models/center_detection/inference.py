"""Inferencia de Center Voting por ventanas sobre fotos completas."""

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.cropping import Cropper
from src.models.factory import create_model

from .center_voting_detector import CenterVotingDetector, _image_tensor
from .voting import decode_votes, merge_votes


def load_detector(weights, device: str = "cpu") -> CenterVotingDetector:
    """Carga un checkpoint de Center Voting para inferencia."""
    return create_model(
        "center-voting", weights, device=device, backbone_mode="layer4"
    ).eval()


@torch.inference_mode()
def detect_centers(
    model, path, cropper: Cropper, confidence: float, merge_radius: float = 12.0
) -> pd.DataFrame:
    """Corre center-voting por ventanas y fusiona los votos en píxeles de la foto.

    La fusión se hace sobre la foto completa, así un daño visible en dos ventanas
    solapadas da un solo centro.
    """
    with Image.open(path) as photo:
        image = np.asarray(photo.convert("RGB"))
    height, width = image.shape[:2]
    device = next(model.parameters()).device
    model.eval()
    votes, scores = [], []
    for window in cropper.plan((height, width)).windows:
        crop = Image.fromarray(cropper.extract(image, window))
        inputs = _image_tensor(crop, None).unsqueeze(0).to(device)
        logits, offsets = model(inputs)
        local_votes, local_scores = decode_votes(
            logits[0, 0],
            offsets[0],
            stride=model.stride,
            confidence=confidence,
            image_size=(window.width, window.height),
        )
        votes.append(local_votes + (window.x0, window.y0))
        scores.append(local_scores)
    votes, scores = np.concatenate(votes), np.concatenate(scores)
    if not len(votes):
        return pd.DataFrame(columns=["x", "y", "confidence"])
    keep = merge_votes(votes, scores, merge_radius)
    return pd.DataFrame(
        {"x": votes[keep, 0], "y": votes[keep, 1], "confidence": scores[keep]}
    )
