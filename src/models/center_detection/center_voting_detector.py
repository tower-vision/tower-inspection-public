from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import (
    RegNet_Y_1_6GF_Weights,
    ResNet18_Weights,
    regnet_y_1_6gf,
    resnet18,
)
from torchvision.transforms.functional import normalize, to_tensor

from src.cropping import Cropper
from src.preprocessing.center_detection.split import load_center_regions
from src.utils.points import match_points

from .base import BaseCenterDetector, CenterDetection
from .voting import decode_votes, merge_votes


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

        stage_channels = self._init_backbone(backbone, weights)
        self._freeze_backbone(backbone_mode)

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

    def _init_backbone(
        self,
        backbone: str,
        weights: ResNet18_Weights | RegNet_Y_1_6GF_Weights | Literal["imagenet"] | None,
    ) -> tuple[int, int, int, int]:
        """Registra las etapas del encoder y devuelve sus canales de salida."""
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
            return (64, 128, 256, 512)

        if backbone == "regnet_y_1_6gf":
            encoder = regnet_y_1_6gf(
                weights=(
                    RegNet_Y_1_6GF_Weights.DEFAULT if weights == "imagenet" else weights
                )
            )
            self.stem = encoder.stem
            self.layer1, self.layer2, self.layer3, self.layer4 = encoder.trunk_output
            return (48, 120, 336, 888)

        raise ValueError("backbone debe ser resnet18 o regnet_y_1_6gf")

    def _freeze_backbone(self, backbone_mode: str) -> None:
        blocks = (self.stem, self.layer1, self.layer2, self.layer3, self.layer4)
        self._frozen_backbone = {
            "frozen": blocks,
            "layer4": blocks[:-1],
            "layer3": blocks[:-2],
            "all": (),
        }[backbone_mode]
        for block in self._frozen_backbone:
            block.requires_grad_(False).eval()

    @staticmethod
    def _head(out_channels: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, kernel_size=1),
        )

    def _extract_features(self, images: Tensor) -> tuple[Tensor, ...]:
        """Devuelve las cuatro escalas del encoder, de mayor a menor resolución."""
        c2 = self.layer1(self.stem(images))
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c2, c3, c4, c5

    def _fuse_features(self, features: tuple[Tensor, ...]) -> Tensor:
        """Proyecta las escalas a 128 canales y las suma de menor a mayor resolución."""
        projected = [
            lateral(feature)
            for lateral, feature in zip(self.laterals, features, strict=True)
        ]
        fused = projected[-1]
        for lateral in reversed(projected[:-1]):
            fused = lateral + F.interpolate(
                fused, size=lateral.shape[-2:], mode="nearest"
            )
        return self.refine(fused)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        """Recibe RGB normalizado [B, 3, H, W].

        Devuelve logits [B, 1, H', W'] para BCE y offsets lineales (dx, dy)
        [B, 2, H', W'] en unidades de grilla. Un voto va a stride * (celda + offset).
        """
        features = self._extract_features(images)
        fused = self._fuse_features(features)
        return self.score_head(fused), self.offset_head(fused)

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

        parameter = next(self.parameters())
        self.eval()
        logits, offsets = self(
            inputs.unsqueeze(0).to(device=parameter.device, dtype=parameter.dtype)
        )
        input_height, input_width = inputs.shape[-2:]
        votes, scores = decode_votes(
            logits[0, 0],
            offsets[0],
            stride=self.stride,
            confidence=confidence,
            image_size=(width, height),
            scale_xy=(width / input_width, height / input_height),
        )

        detections = []
        for index in merge_votes(votes, scores, merge_radius):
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
        cropper: Cropper | None = None,
    ) -> dict[str, float]:
        """Evalúa un split del JSONL mediante matching uno a uno.

        Ambos radios se expresan en píxeles de la imagen original. La precisión,
        el recall y F1 se calculan con los totales del split. Sin aciertos, las
        distancias se devuelven como NaN. Con cropper, fusiona los votos de las
        ventanas a resolución original antes de evaluar cada foto.
        """
        annotations = load_center_regions(data, split)
        if device is not None:
            self.to(f"cuda:{device}" if str(device).isdigit() else device)
        return self._evaluate_samples(
            [(row.path, row.points) for row in annotations],
            confidence=confidence,
            match_radius=match_radius,
            merge_radius=merge_radius,
            imgsz=imgsz,
            ignore_regions=[row.ignore_regions for row in annotations],
            cropper=cropper,
        )

    def _evaluate_samples(
        self,
        samples: list[tuple[Path, np.ndarray]],
        *,
        confidence: float,
        match_radius: float,
        merge_radius: float,
        imgsz: int | None,
        ignore_regions: list[np.ndarray] | None = None,
        cropper: Cropper | None = None,
    ) -> dict[str, float]:
        """Calcula métricas sobre las muestras ya cargadas de un split."""
        tp = fp = fn = 0
        distances = []
        modes = [(module, module.training) for module in self.modules()]
        try:
            for index, (image, truth) in enumerate(samples):
                if cropper is None:
                    predictions = self.predict(
                        image, confidence, merge_radius=merge_radius, imgsz=imgsz
                    )
                    centers = [prediction.center for prediction in predictions]
                else:
                    from .inference import detect_centers

                    detections = detect_centers(
                        self, image, cropper, confidence, merge_radius
                    )
                    centers = detections[["x", "y"]].to_numpy()
                result = match_points(centers, truth, match_radius)
                tp += result["tp"]
                fp += result["fp"]
                fn += result["fn"]
                if ignore_regions is not None and len(regions := ignore_regions[index]):
                    matched = {prediction for prediction, _, _ in result["pairs"]}
                    for prediction, (x, y) in enumerate(centers):
                        if prediction in matched:
                            continue
                        inside = (
                            (regions[:, 0] <= x) & (x < regions[:, 2])
                            & (regions[:, 1] <= y) & (y < regions[:, 3])
                        )
                        fp -= int(inside.any())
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
