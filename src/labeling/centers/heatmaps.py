"""Convierte la confianza de center-voting en una capa PNG de la foto."""

from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.cropping import Cropper
from src.models.center_detection.center_voting_detector import _image_tensor
from src.models.factory import create_model


class HeatmapRenderer:
    def __init__(self, weights: Path):
        self.device = "cpu"
        if torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        self.model = create_model("center-voting", weights, device=self.device).eval()
        self.cropper = Cropper()

    @torch.inference_mode()
    def render(self, image_path: Path) -> bytes:
        with Image.open(image_path) as source:
            image = np.asarray(source.convert("RGB"))

        shape = image.shape[:2]
        stride = self.model.stride
        scores = np.zeros(shape, dtype=np.uint8)
        for window in self.cropper.plan(shape).windows:
            crop = Image.fromarray(self.cropper.extract(image, window))
            inputs = _image_tensor(crop, None).unsqueeze(0).to(self.device)
            logits, _ = self.model(inputs)
            confidence = logits[0, 0].float().sigmoid().cpu().numpy()
            cells = np.rint(confidence * 255).astype(np.uint8)

            # Cada celda cubre stride × stride píxeles del recorte original.
            tile = cells.repeat(stride, axis=0).repeat(stride, axis=1)
            region = scores[
                window.y0 : window.y0 + window.height,
                window.x0 : window.x0 + window.width,
            ]
            np.maximum(region, tile[:window.height, :window.width], out=region)

        layer = Image.fromarray(scores).reduce(stride)
        palette = []
        for score in range(256):
            confidence = score / 255
            palette.extend((round(130 + 125 * confidence), 25, 235))
        alpha = bytes(round(215 * (score / 255) ** 1.3) for score in range(256))
        layer.putpalette(palette)
        buffer = BytesIO()
        layer.save(buffer, "PNG", transparency=alpha)
        return buffer.getvalue()
