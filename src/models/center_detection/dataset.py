"""Dataset y dataloaders para el entrenamiento por votos de centro."""

from collections import Counter
from pathlib import Path

import albumentations as A
import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.preprocessing.center_detection import load_center_samples, load_center_split
from src.utils.augmentations import build_albumentations

from .center_voting_detector import _image_tensor


class CenterDataset(Dataset):
    """Devuelve la imagen con padding, dos máscaras y los offsets de la grilla."""

    def __init__(
        self,
        samples: list[tuple[Path, np.ndarray]],
        imgsz: int,
        stride: int,
        fliplr: float = 0,
        color_jitter: float = 0,
        *,
        augmentations: dict[str, dict] | None = None,
    ) -> None:
        self.samples = samples
        self.imgsz = imgsz
        self.stride = stride
        
        if augmentations is None:
            # Compatibilidad con recetas anteriores al bloque augmentations.
            augmentations = {}
            if fliplr:
                augmentations["HorizontalFlip"] = {"p": fliplr}
            if color_jitter:
                augmentations["ColorJitter"] = {
                    "brightness": color_jitter,
                    "contrast": color_jitter,
                    "saturation": 0,
                    "hue": 0,
                    "p": 1,
                }
        self.augmentation = (
            A.Compose(
                build_albumentations(augmentations),
                keypoint_params=A.KeypointParams(format="xy", remove_invisible=True),
            )
            if augmentations
            else None
        )
        self.augmentation_seed: int | None = None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        path, points = self.samples[index]
        with Image.open(path) as source:
            image = source.convert("RGB")

        if self.augmentation is not None:
            # Cada worker usa su propia secuencia, reproducible con la semilla de Torch.
            seed = torch.initial_seed()
            if seed != self.augmentation_seed:
                self.augmentation.set_random_seed(seed)
                self.augmentation_seed = seed
            augmented = self.augmentation(image=np.asarray(image), keypoints=points)
            image = Image.fromarray(augmented["image"])
            points = augmented["keypoints"]

        # El resize mueve los centros a la escala de entrada antes de armar los votos.
        width, height = image.size
        inputs = _image_tensor(image, self.imgsz)
        input_height, input_width = inputs.shape[-2:]
        points = points * (input_width / width, input_height / height)
        valid, positive, offsets = self._targets(points, input_height, input_width)
        inputs = F.pad(
            inputs, (0, self.imgsz - input_width, 0, self.imgsz - input_height)
        )
        return inputs, valid, positive, offsets

    def _targets(
        self, points: np.ndarray, height: int, width: int
    ) -> tuple[Tensor, Tensor, Tensor]:
        grid = self.imgsz // self.stride
        valid_height = (height + self.stride - 1) // self.stride
        valid_width = (width + self.stride - 1) // self.stride
        valid = np.zeros((grid, grid), dtype=bool)
        valid[:valid_height, :valid_width] = True

        distances = np.full((grid, grid), np.inf, dtype=np.float32)
        offsets = np.zeros((2, grid, grid), dtype=np.float32)
        # Cada celda de la ventana 3×3 vota al centro más cercano que la cubre.
        for x, y in points / self.stride:
            col, row = int(x), int(y)
            for j in range(max(0, row - 1), min(valid_height, row + 2)):
                for i in range(max(0, col - 1), min(valid_width, col + 2)):
                    distance = (x - i) ** 2 + (y - j) ** 2
                    if distance < distances[j, i]:
                        distances[j, i] = distance
                        offsets[:, j, i] = (x - i, y - j)

        positive = np.isfinite(distances)
        return (
            torch.from_numpy(valid),
            torch.from_numpy(positive),
            torch.from_numpy(offsets),
        )


class CenterDataModule:
    """Carga los splits y crea sus DataLoaders con aumentos solo en train."""

    def __init__(
        self,
        data: Path | str,
        imgsz: int,
        stride: int,
        batch_size: int,
        *,
        workers: int = 0,
        fliplr: float = 0,
        color_jitter: float = 0,
        augmentations: dict[str, dict] | None = None,
        synthetic_data: Path | str | None = None,
        validation: bool = True,
        balance_towers: bool = True,
    ) -> None:
        train_samples = load_center_samples(data, "train")
        val_samples = load_center_split(data, "val") if validation else None
        if synthetic_data:
            train_samples.extend(load_center_samples(synthetic_data, "train"))

        towers = [tower_id for _, _, tower_id in train_samples]
        counts = Counter(towers)
        self.train_sampler = None
        if balance_towers and len(counts) > 1 and None not in counts:
            self.train_sampler = WeightedRandomSampler(
                [1 / counts[tower_id] for tower_id in towers],
                num_samples=len(train_samples),
                replacement=True,
            )
        self.train_dataset = CenterDataset(
            [(path, points) for path, points, _ in train_samples],
            imgsz,
            stride,
            fliplr=fliplr,
            color_jitter=color_jitter,
            augmentations=augmentations,
        )
        self.val_dataset = (
            CenterDataset(val_samples, imgsz, stride)
            if val_samples is not None
            else None
        )
        self.batch_size = batch_size
        self.workers = workers

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=self.train_sampler is None,
            sampler=self.train_sampler,
            num_workers=self.workers,
        )

    def val_dataloader(self) -> DataLoader | None:
        if self.val_dataset is None:
            return None
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.workers,
        )
