"""Inferencia de Center Voting por ventanas sobre fotos completas."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.spatial import cKDTree
from tqdm.auto import tqdm

from src.cropping import Cropper
from src.models.factory import create_model

from .center_voting_detector import CenterVotingDetector, _image_tensor


def load_detector(weights, device: str = "cpu") -> CenterVotingDetector:
    """Carga un checkpoint de Center Voting para inferencia."""
    return create_model(
        "center-voting", weights, device=device, backbone_mode="layer4"
    ).eval()


def _merge(votes: np.ndarray, scores: np.ndarray, radius: float) -> np.ndarray:
    """Fusión greedy: el voto de mayor confianza absorbe a sus vecinos a ``radius`` px."""
    tree, suppressed, keep = cKDTree(votes), np.zeros(len(votes), bool), []
    for i in np.argsort(-scores, kind="stable"):
        if not suppressed[i]:
            keep.append(i)
            suppressed[tree.query_ball_point(votes[i], radius)] = True
    return np.asarray(keep, int)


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
    for w in cropper.plan((height, width)).windows:
        crop = Image.fromarray(cropper.extract(image, w))
        logits, offsets = model(_image_tensor(crop, None).unsqueeze(0).to(device))
        s = logits[0, 0].float().sigmoid()
        rows, cols = torch.where(s >= confidence)
        local = model.stride * (
            torch.stack((cols, rows), 1) + offsets[0][:, rows, cols].T.float()
        )
        local = local.cpu().numpy()
        inside = (
            (local >= 0).all(1) & (local[:, 0] < w.width) & (local[:, 1] < w.height)
        )
        votes.append(local[inside] + (w.x0, w.y0))
        scores.append(s[rows, cols].cpu().numpy()[inside])
    votes, scores = np.concatenate(votes), np.concatenate(scores)
    if not len(votes):
        return pd.DataFrame(columns=["x", "y", "confidence"])
    keep = _merge(votes, scores, merge_radius)
    return pd.DataFrame(
        {"x": votes[keep, 0], "y": votes[keep, 1], "confidence": scores[keep]}
    )


def main() -> None:
    """Ejecuta la inferencia en un proceso separado de COLMAP."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--photos", type=Path, required=True, help="JSON de nombres y rutas de fotos."
    )
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confidence", type=float, required=True)
    parser.add_argument("--merge-radius", type=float, required=True)
    args = parser.parse_args()

    photos = json.loads(args.photos.read_text(encoding="utf-8"))
    model, cropper = load_detector(args.weights), Cropper()
    detections = pd.concat(
        [
            detect_centers(
                model, path, cropper, args.confidence, args.merge_radius
            ).assign(image_name=name)
            for name, path in tqdm(photos.items(), unit="foto")
        ],
        ignore_index=True,
    )
    detections.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
