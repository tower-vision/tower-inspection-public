"""Dataset y dataloaders para el entrenamiento por votos de centro."""

from collections import Counter
from math import ceil, floor
from pathlib import Path

import albumentations as A
import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.preprocessing.center_detection.split import load_center_regions
from src.utils.augmentations import build_albumentations

from .center_voting_detector import _image_tensor


class CenterDataset(Dataset):
    """Devuelve la imagen con padding, dos máscaras y los offsets de la grilla."""

    def __init__(
        self,
        samples: list[tuple[Path, np.ndarray]],
        imgsz: int,
        stride: int,
        *,
        augmentations: dict[str, dict] | None = None,
        ignored_points: list[np.ndarray] | None = None,
        ignore_regions: list[np.ndarray] | None = None,
    ) -> None:
        self.samples = samples
        self.ignored_points = ignored_points
        self.ignore_regions = ignore_regions
        self.imgsz = imgsz
        self.stride = stride

        self.augmentation = None
        if augmentations:
            self.augmentation = A.Compose(
                build_albumentations(augmentations),
                keypoint_params=A.KeypointParams(
                    format="xy", remove_invisible=True, label_fields=["is_ignored"]
                ),
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        path, points = self.samples[index]
        with Image.open(path) as source:
            image = source.convert("RGB")

        ignored = (
            self.ignored_points[index]
            if self.ignored_points is not None
            else np.empty((0, 2))
        )
        keypoints = np.concatenate((points, ignored))
        is_ignored = np.arange(len(keypoints)) >= len(points)
        region_mask = None
        if self.ignore_regions is not None and len(regions := self.ignore_regions[index]):
            region_mask = np.zeros((image.height, image.width), dtype=np.uint8)
            for x0, y0, x1, y1 in regions:
                region_mask[floor(y0):ceil(y1), floor(x0):ceil(x1)] = 1
        image, keypoints, is_ignored, region_mask = self._augment(
            image, keypoints, is_ignored, region_mask
        )
        inputs, keypoints = self._resize_sample(image, keypoints)
        input_height, input_width = inputs.shape[-2:]
        valid, positive, offsets = self._targets(
            keypoints[~is_ignored], input_height, input_width, keypoints[is_ignored],
            region_mask,
        )
        padding = (0, self.imgsz - input_width, 0, self.imgsz - input_height)
        return F.pad(inputs, padding), valid, positive, offsets

    def _augment(
        self, image: Image.Image, points: np.ndarray, is_ignored: np.ndarray,
        region_mask: np.ndarray | None,
    ) -> tuple[Image.Image, np.ndarray, np.ndarray, np.ndarray | None]:
        if self.augmentation is None:
            return image, points, is_ignored, region_mask

        # Cada worker inicia su propia secuencia y la conserva entre muestras.
        seed = torch.initial_seed()
        if self.augmentation.seed != seed:
            self.augmentation.set_random_seed(seed)
        augmented = self.augmentation(
            image=np.asarray(image), keypoints=points, is_ignored=is_ignored.tolist(),
            **({"mask": region_mask} if region_mask is not None else {}),
        )
        return (
            Image.fromarray(augmented["image"]),
            augmented["keypoints"],
            np.asarray(augmented["is_ignored"], dtype=bool),
            augmented.get("mask"),
        )

    def _resize_sample(
        self, image: Image.Image, points: np.ndarray
    ) -> tuple[Tensor, np.ndarray]:
        """Normaliza la imagen y lleva los centros a la resolución de entrada."""
        width, height = image.size
        inputs = _image_tensor(image, self.imgsz)
        input_height, input_width = inputs.shape[-2:]
        scale_xy = (input_width / width, input_height / height)
        return inputs, points * scale_xy

    def _targets(
        self, points: np.ndarray, height: int, width: int, ignored: np.ndarray,
        region_mask: np.ndarray | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        grid = self.imgsz // self.stride
        valid_height = ceil(height / self.stride)
        valid_width = ceil(width / self.stride)
        valid = np.zeros((grid, grid), dtype=bool)
        valid[:valid_height, :valid_width] = True

        if region_mask is not None:
            if region_mask.shape != (height, width):
                region_mask = np.asarray(
                    Image.fromarray(region_mask).resize((width, height), Image.Resampling.NEAREST)
                )
            rows = np.arange(0, height, self.stride)
            cols = np.arange(0, width, self.stride)
            masked_cells = np.logical_or.reduceat(
                np.logical_or.reduceat(region_mask != 0, rows, axis=0), cols, axis=1
            )
            valid[:valid_height, :valid_width] &= ~masked_cells

        for x, y in ignored / self.stride:
            valid[
                max(0, int(y) - 1) : min(valid_height, int(y) + 2),
                max(0, int(x) - 1) : min(valid_width, int(x) + 2),
            ] = False

        nearest_distance_sq = np.full((grid, grid), np.inf, dtype=np.float32)
        offsets = np.zeros((2, grid, grid), dtype=np.float32)
        # Cada celda de la ventana 3×3 vota al centro más cercano que la cubre.
        for x, y in points / self.stride:
            rows = range(max(0, int(y) - 1), min(valid_height, int(y) + 2))
            cols = range(max(0, int(x) - 1), min(valid_width, int(x) + 2))
            for row in rows:
                for col in cols:
                    dx, dy = x - col, y - row
                    distance_sq = dx**2 + dy**2
                    if distance_sq < nearest_distance_sq[row, col]:
                        nearest_distance_sq[row, col] = distance_sq
                        offsets[:, row, col] = (dx, dy)

        positive = np.isfinite(nearest_distance_sq)
        valid |= positive
        return (
            torch.from_numpy(valid),
            torch.from_numpy(positive),
            torch.from_numpy(offsets),
        )


def _build_train_sampler(
    samples: list[tuple[Path, np.ndarray, str | None, str]],
    *,
    balance_towers: bool,
    synthetic_fraction: float | None,
    match_real_epoch_size: bool,
    train_epoch_size: int | None = None,
) -> WeightedRandomSampler | None:
    """Balancea por torre y ajusta el peso total de los recortes sintéticos."""
    towers = [tower for _, _, tower, _ in samples]
    tower_counts = Counter(towers)
    use_tower_weights = (
        balance_towers and len(tower_counts) > 1 and None not in tower_counts
    )

    is_synthetic = [source == "synthetic" for _, _, _, source in samples]
    real_count = is_synthetic.count(False)
    has_both_sources = 0 < real_count < len(samples)
    epoch_size = train_epoch_size
    if epoch_size is None:
        epoch_size = real_count if match_real_epoch_size else len(samples)
    if epoch_size == 0:
        raise ValueError("match_real_epoch_size requiere recortes reales")

    adjust_fraction = synthetic_fraction is not None and has_both_sources
    if not use_tower_weights and not adjust_fraction and epoch_size == len(samples):
        return None

    weights = [1.0] * len(samples)
    if use_tower_weights:
        weights = [1 / tower_counts[tower] for tower in towers]
    if adjust_fraction:
        totals = Counter()
        for synthetic, weight in zip(is_synthetic, weights):
            totals[synthetic] += weight
        fractions = {False: 1 - synthetic_fraction, True: synthetic_fraction}
        weights = [
            weight * fractions[synthetic] / totals[synthetic]
            for synthetic, weight in zip(is_synthetic, weights)
        ]
    return WeightedRandomSampler(weights, num_samples=epoch_size, replacement=True)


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
        augmentations: dict[str, dict] | None = None,
        synthetic_data: Path | str | None = None,
        synthetic_fraction: float | None = None,
        match_real_epoch_size: bool = False,
        train_epoch_size: int | None = None,
        validation: bool = True,
        balance_towers: bool = True,
    ) -> None:
        if train_epoch_size is not None:
            if type(train_epoch_size) is not int or train_epoch_size < 1:
                raise ValueError("train_epoch_size debe ser un entero positivo")
            if match_real_epoch_size:
                raise ValueError("Elegí train_epoch_size o match_real_epoch_size")
        if synthetic_fraction is not None and (
            type(synthetic_fraction) not in (int, float)
            or not 0 <= synthetic_fraction <= 1
        ):
            raise ValueError("synthetic_fraction debe estar entre 0 y 1")

        train_samples = load_center_regions(data, "train")
        if synthetic_data:
            train_samples.extend(
                row._replace(source="synthetic")
                for row in load_center_regions(
                    synthetic_data, "train"
                )
            )

        self.train_sampler = _build_train_sampler(
            [
                (row.path, row.points, row.tower_id, row.source)
                for row in train_samples
            ],
            balance_towers=balance_towers,
            synthetic_fraction=synthetic_fraction,
            match_real_epoch_size=match_real_epoch_size,
            train_epoch_size=train_epoch_size,
        )
        self.train_dataset = CenterDataset(
            [(row.path, row.points) for row in train_samples],
            imgsz,
            stride,
            augmentations=augmentations,
            ignored_points=[row.ignored for row in train_samples],
            ignore_regions=[row.ignore_regions for row in train_samples],
        )
        self.val_dataset = None
        if validation:
            val_samples = load_center_regions(data, "val")
            self.val_dataset = CenterDataset(
                [(row.path, row.points) for row in val_samples],
                imgsz,
                stride,
                ignored_points=[row.ignored for row in val_samples],
                ignore_regions=[row.ignore_regions for row in val_samples],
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
