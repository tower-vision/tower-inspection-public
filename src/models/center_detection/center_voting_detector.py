from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import torch
from PIL import Image
from scipy.spatial import cKDTree
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import (
    RegNet_Y_1_6GF_Weights,
    ResNet18_Weights,
    regnet_y_1_6gf,
    resnet18,
)
from torchvision.transforms.functional import normalize, to_tensor

from src.preprocessing.center_detection import load_center_split
from src.utils.points import match_points

from .base import BaseCenterDetector, CenterDetection


def _image_tensor(image: Image.Image, imgsz: int | None) -> Tensor:
    width, height = image.size
    if imgsz is not None and max(width, height) > imgsz:
        scale = imgsz / max(width, height)
        resized = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = image.resize(resized, Image.Resampling.BILINEAR)
    return normalize(
        to_tensor(image),
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )


class CenterVotingDetector(nn.Module, BaseCenterDetector):
    """Detector de una clase con fusión multiescala a stride 4."""

    stride = 4

    def __init__(
        self,
        weights: (
            ResNet18_Weights | RegNet_Y_1_6GF_Weights | Literal["imagenet"] | None
        ) = None,
        *,
        backbone: str = "resnet18",
        backbone_mode: Literal["frozen", "layer4", "layer3", "all"] | None = None,
    ) -> None:
        """Por defecto congela el backbone preentrenado.

        Con weights=None el encoder arranca entrenable. backbone_mode permite
        congelarlo o ajustar la última etapa, las dos últimas o todo el encoder.
        """
        super().__init__()
        if backbone_mode is None:
            backbone_mode = "frozen" if weights is not None else "all"
        if backbone_mode not in ("frozen", "layer4", "layer3", "all"):
            raise ValueError("backbone_mode debe ser frozen, layer4, layer3 o all")

        if backbone == "resnet18":
            encoder = resnet18(
                weights=ResNet18_Weights.DEFAULT if weights == "imagenet" else weights
            )
            self.stem = nn.Sequential(
                encoder.conv1, encoder.bn1, encoder.relu, encoder.maxpool
            )
            self.layer1 = encoder.layer1
            self.layer2 = encoder.layer2
            self.layer3 = encoder.layer3
            self.layer4 = encoder.layer4
            stage_channels = (64, 128, 256, 512)

        elif backbone == "regnet_y_1_6gf":
            encoder = regnet_y_1_6gf(
                weights=(
                    RegNet_Y_1_6GF_Weights.DEFAULT if weights == "imagenet" else weights
                )
            )
            self.stem = encoder.stem
            self.layer1, self.layer2, self.layer3, self.layer4 = encoder.trunk_output
            stage_channels = (48, 120, 336, 888)
        else:
            raise ValueError("backbone debe ser resnet18 o regnet_y_1_6gf")

        blocks = (self.stem, self.layer1, self.layer2, self.layer3, self.layer4)
        self._frozen_backbone = {
            "frozen": blocks,
            "layer4": blocks[:-1],
            "layer3": blocks[:-2],
            "all": (),
        }[backbone_mode]
        for block in self._frozen_backbone:
            block.requires_grad_(False).eval()

        self.laterals = nn.ModuleList(
            nn.Conv2d(channels, 128, kernel_size=1) for channels in stage_channels
        )
        self.refine = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.ReLU(inplace=True),
        )
        self.score_head = self._head(1)
        self.offset_head = self._head(2)

    @staticmethod
    def _head(out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, kernel_size=1),
        )

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        """Recibe RGB normalizado [B, 3, H, W].

        Devuelve logits [B, 1, H', W'] para BCE y offsets lineales (dx, dy)
        [B, 2, H', W'] en unidades de grilla. Un voto va a stride * (celda + offset).
        """
        c2 = self.layer1(self.stem(images))
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        l2, l3, l4, l5 = (
            lateral(feature)
            for lateral, feature in zip(self.laterals, (c2, c3, c4, c5), strict=True)
        )

        fused = l5
        for lateral in (l4, l3, l2):
            fused = lateral + F.interpolate(
                fused, size=lateral.shape[-2:], mode="nearest"
            )

        features = self.refine(fused)
        return self.score_head(features), self.offset_head(features)

    @torch.inference_mode()
    def predict(
        self,
        image: Path | str,
        confidence: float,
        *,
        merge_radius: float = 4.0,
        imgsz: int | None = None,
    ) -> list[CenterDetection]:
        """Filtra votos y fusiona vecinos en píxeles de la imagen original.

        Si se indica imgsz, limita el lado mayor de la entrada y reproyecta
        los votos a la resolución original antes de fusionarlos.
        """
        if not 0 <= confidence <= 1:
            raise ValueError("confidence debe estar entre 0 y 1")
        if not 0 <= merge_radius < float("inf"):
            raise ValueError("merge_radius debe ser finito y no negativo")
        if imgsz is not None and (type(imgsz) is not int or imgsz <= 0):
            raise ValueError("imgsz debe ser un entero positivo")

        with Image.open(image) as source:
            width, height = source.size
            inputs = _image_tensor(source.convert("RGB"), imgsz)
            input_height, input_width = inputs.shape[-2:]

        parameter = next(self.parameters())
        self.eval()
        logits, offsets = self(
            inputs.unsqueeze(0).to(device=parameter.device, dtype=parameter.dtype)
        )
        scores = logits[0, 0].float().sigmoid()
        rows, cols = torch.where(scores >= confidence)
        votes = self.stride * (
            torch.stack((cols, rows), dim=1) + offsets[0, :, rows, cols].T.float()
        )
        if (input_width, input_height) != (width, height):
            votes *= votes.new_tensor((width / input_width, height / input_height))
        x, y = votes.unbind(dim=1)
        valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        votes = votes[valid].cpu().numpy()
        scores = scores[rows, cols][valid].cpu().numpy()
        if not len(votes):
            return []

        neighbors = cKDTree(votes)
        order = (-scores).argsort(kind="stable")
        suppressed = set()
        detections = []
        for index in order:
            if index in suppressed:
                continue
            x, y = votes[index]
            detections.append(
                CenterDetection(
                    center=(
                        min(round(float(x)), width - 1),
                        min(round(float(y)), height - 1),
                    ),
                    confidence=float(scores[index]),
                    class_id=0,
                )
            )
            suppressed.update(neighbors.query_ball_point(votes[index], merge_radius))
        return detections

    def train(
        self,
        mode: bool | dict[str, Any] = True,
        device: str | None = None,
        *,
        config: dict[str, Any] | None = None,
    ) -> Self | Path:
        """Cambia el modo de PyTorch y mantiene fijas las BatchNorm congeladas."""
        if config is not None or isinstance(mode, dict):
            from .training import fit

            if config is not None and isinstance(mode, dict):
                raise TypeError("Indicá la configuración una sola vez")
            return fit(self, config if config is not None else mode, device or "cpu")
        if not isinstance(mode, bool) or device is not None:
            raise TypeError("Usá train(mode) o train(config, device)")
        super().train(mode)
        if mode:
            for block in self._frozen_backbone:
                block.eval()
        return self

    def evaluate(
        self,
        data: Path | str,
        split: str,
        *,
        confidence: float = 0.5,
        match_radius: float = 20.0,
        merge_radius: float = 4.0,
        imgsz: int | None = None,
        device: str | None = None,
    ) -> dict[str, float]:
        """Evalúa un split del JSONL mediante matching uno a uno.

        Ambos radios se expresan en píxeles de la imagen original. La precisión,
        el recall y F1 se calculan con los totales del split. Sin aciertos, las
        distancias se devuelven como NaN.
        """
        samples = load_center_split(data, split)
        if device is not None:
            self.to(f"cuda:{device}" if str(device).isdigit() else device)
        return self._evaluate_samples(
            samples,
            confidence=confidence,
            match_radius=match_radius,
            merge_radius=merge_radius,
            imgsz=imgsz,
        )

    def _evaluate_samples(
        self,
        samples: list[tuple[Path, np.ndarray]],
        *,
        confidence: float,
        match_radius: float,
        merge_radius: float,
        imgsz: int | None,
    ) -> dict[str, float]:
        """Calcula métricas sobre las muestras ya cargadas de un split."""
        tp = fp = fn = 0
        distances = []
        modes = [(module, module.training) for module in self.modules()]
        try:
            for image, truth in samples:
                predictions = self.predict(
                    image, confidence, merge_radius=merge_radius, imgsz=imgsz
                )
                result = match_points(
                    [prediction.center for prediction in predictions],
                    truth,
                    match_radius,
                )
                tp += result["tp"]
                fp += result["fp"]
                fn += result["fn"]
                distances.extend(distance for _, _, distance in result["pairs"])
        finally:
            for module, training in modes:
                module.training = training

        return {
            "images": float(len(samples)),
            "tp": float(tp),
            "fp": float(fp),
            "fn": float(fn),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
            "fp_per_image": fp / len(samples),
            "median_distance_px": float(np.median(distances)) if distances else np.nan,
            "p90_distance_px": float(np.percentile(distances, 90))
            if distances
            else np.nan,
        }

    def save_weights(self, destination: Path | str, name: str) -> None:
        torch.save(self.state_dict(), Path(destination) / name)
