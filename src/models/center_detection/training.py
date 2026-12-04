"""Entrenamiento y validación del detector de centros."""

from collections.abc import Callable
from functools import partial
from itertools import islice
from math import cos, isfinite, pi
from pathlib import Path

import torch
from torch import Tensor
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler
from torch.utils.data import DataLoader

from .center_voting_detector import CenterVotingDetector
from .dataset import CenterDataModule, CenterDataset
from .loss import CenterVotingLoss

__all__ = ["CenterDataset", "CenterTrainer", "fit"]


class CenterTrainer:
    """Ejecuta los bucles de PyTorch y guarda los pesos más recientes y los mejores."""

    def __init__(
        self,
        model: CenterVotingDetector,
        device: torch.device,
        loss_fn: CenterVotingLoss,
        optimizer: Optimizer,
        scheduler: LRScheduler,
        *,
        patience: int,
        accumulate: int = 1,
        grad_clip: float | None = None,
    ) -> None:
        self.model = model
        self.device = device
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.patience = patience
        self.accumulate = accumulate
        self.grad_clip = grad_clip

    def _batch_loss(self, batch: tuple[Tensor, Tensor, Tensor, Tensor]) -> Tensor:
        images, valid, positive, targets = (tensor.to(self.device) for tensor in batch)
        return self.loss_fn(self.model(images), valid, positive, targets)

    def train_loop(self, dataloader: DataLoader) -> float:
        """Entrena una época y promedia la pérdida por imagen."""
        self.model.train()
        total_loss = 0.0
        epoch_size = len(dataloader.sampler)
        batches = iter(dataloader)
        samples_per_step = dataloader.batch_size * self.accumulate

        for start in range(0, len(dataloader), self.accumulate):
            self.optimizer.zero_grad(set_to_none=True)
            # El último grupo también se normaliza por sus imágenes reales.
            group_size = min(
                samples_per_step, epoch_size - start * dataloader.batch_size
            )
            for batch in islice(batches, self.accumulate):
                batch_size = len(batch[0])
                loss = self._batch_loss(batch)
                (loss * (batch_size / group_size)).backward()
                total_loss += loss.item() * batch_size

            if self.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.grad_clip, error_if_nonfinite=True
                )
            self.optimizer.step()

        self.optimizer.zero_grad(set_to_none=True)
        return total_loss / epoch_size

    @torch.no_grad()
    def val_loop(self, dataloader: DataLoader) -> float:
        """Calcula la pérdida de validación sin gradientes."""
        self.model.eval()
        total_loss = 0.0
        for batch in dataloader:
            total_loss += self._batch_loss(batch).item() * len(batch[0])
        return total_loss / len(dataloader.dataset)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader | None,
        epochs: int,
        output: Path,
        *,
        validation_metrics: Callable[[], dict[str, float]] | None = None,
    ) -> Path:
        """Entrena hasta agotar las épocas o la paciencia."""
        output.mkdir(parents=True, exist_ok=False)
        last_checkpoint = output / "last.pt"
        pending_checkpoint = output / "last.pt.tmp"
        best_score, best_epoch = (float("-inf"), float("-inf")), 0

        for epoch in range(1, epochs + 1):
            train_loss = self.train_loop(train_loader)
            val_loss = self.val_loop(val_loader) if val_loader is not None else None
            if not isfinite(train_loss) or (val_loss is not None and not isfinite(val_loss)):
                raise RuntimeError("El entrenamiento produjo una pérdida no finita")

            lr = self.optimizer.param_groups[0]["lr"]
            status = (
                f"Epoch {epoch}/{epochs}  lr={lr:.2g}"
                f"  train={train_loss:.4f}"
            )
            if val_loss is not None:
                status += f"  val={val_loss:.4f}"
            f1 = 0.0
            if validation_metrics is not None:
                metrics = validation_metrics()
                f1 = metrics["f1"]
                status += f"  f1={f1:.4f}  fp/image={metrics['fp_per_image']:.2f}"

            # Una interrupción durante el guardado conserva el checkpoint anterior.
            try:
                self.model.save_weights(output, pending_checkpoint.name)
                pending_checkpoint.replace(last_checkpoint)
            finally:
                pending_checkpoint.unlink(missing_ok=True)
            print(status, flush=True)

            if val_loss is not None:
                score = (f1, -val_loss)
                if score > best_score:
                    best_score, best_epoch = score, epoch
                    self.model.save_weights(output, "best.pt")
                elif epoch - best_epoch >= self.patience:
                    break
            self.scheduler.step()

        return output / "best.pt" if val_loader is not None else last_checkpoint


def _validate_config(config: dict, stride: int) -> None:
    imgsz = config["imgsz"]
    if type(imgsz) is not int or imgsz < 64 or imgsz % stride:
        raise ValueError("imgsz debe ser un múltiplo del stride y al menos 64")
    for key in ("epochs", "patience", "accumulate"):
        value = config[key]
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} debe ser un entero positivo")
    if not 0 <= config["fliplr"] <= 1:
        raise ValueError("fliplr debe estar entre 0 y 1")
    warmup = config["warmup_epochs"]
    if type(warmup) is not int or not 0 <= warmup < config["epochs"]:
        raise ValueError("warmup_epochs debe ser un entero entre 0 y epochs - 1")
    if not 0 < config["min_lr_ratio"] <= 1:
        raise ValueError("min_lr_ratio debe ser mayor que 0 y como máximo 1")
    if not all(
        0 <= config[key] < float("inf") for key in ("focal_gamma", "offset_weight")
    ):
        raise ValueError("focal_gamma y offset_weight deben ser finitos y no negativos")
    if (clip := config["grad_clip"]) is not None and not 0 < clip < float("inf"):
        raise ValueError("grad_clip debe ser finito y positivo")
    if (confidence := config["val_confidence"]) is not None and not (
        0 <= confidence <= 1
        and 0 < config["val_match_radius"] < float("inf")
        and 0 <= config["val_merge_radius"] < float("inf")
    ):
        raise ValueError("Revisá el umbral de confianza y los radios de validación")


def _build_optimizer(model: CenterVotingDetector, config: dict) -> AdamW:
    head_names = {"laterals", "refine", "score_head", "offset_head"}
    heads, backbone = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            group = heads if name.partition(".")[0] in head_names else backbone
            group.append(parameter)
    return AdamW(
        [
            {"params": heads, "lr": config["lr0"]},
            {"params": backbone, "lr": config["backbone_lr"]},
        ],
        weight_decay=config["weight_decay"],
    )


def _lr_factor(epoch: int, epochs: int, warmup: int, min_ratio: float) -> float:
    if epoch < warmup:
        return (epoch + 1) / warmup
    progress = min(1.0, (epoch - warmup) / max(1, epochs - warmup - 1))
    return min_ratio + (1 - min_ratio) * (1 + cos(pi * progress)) / 2


def fit(model: CenterVotingDetector, config: dict, device: str) -> Path:
    """Arma los componentes del experimento a partir de su configuración."""
    config = {
        "imgsz": 1024,
        "epochs": 40,
        "patience": 8,
        "batch": 2,
        "accumulate": 1,
        "workers": 0,
        "fliplr": 0.5,
        "color_jitter": 0,
        "augmentations": None,
        "synthetic_data": None,
        "synthetic_fraction": None,
        "match_real_epoch_size": False,
        "validation": True,
        "balance_towers": True,
        "warmup_epochs": 0,
        "min_lr_ratio": 1.0,
        "focal_gamma": 0.0,
        "grad_clip": None,
        "offset_weight": 1.0,
        "val_confidence": None,
        "val_match_radius": 20.0,
        "val_merge_radius": 4.0,
        "seed": 42,
        "lr0": 0.0003,
        "backbone_lr": 0.00003,
        "weight_decay": 0.0001,
        "project": "artifacts/center_detection",
        "name": "resnet18_frozen",
        **config,
    }
    _validate_config(config, model.stride)

    data = CenterDataModule(
        config["data"],
        imgsz=config["imgsz"],
        stride=model.stride,
        batch_size=config["batch"],
        workers=config["workers"],
        fliplr=config["fliplr"],
        color_jitter=config["color_jitter"],
        augmentations=config["augmentations"],
        synthetic_data=config["synthetic_data"],
        synthetic_fraction=config["synthetic_fraction"],
        match_real_epoch_size=config["match_real_epoch_size"],
        validation=config["validation"],
        balance_towers=config["balance_towers"],
    )
    train_loader = data.train_dataloader()
    val_loader = data.val_dataloader()
    validation_metrics = None
    if data.val_dataset is not None and (confidence := config["val_confidence"]) is not None:
        validation_metrics = partial(
            model._evaluate_samples,
            data.val_dataset.samples,
            confidence=confidence,
            match_radius=config["val_match_radius"],
            merge_radius=config["val_merge_radius"],
            imgsz=config["imgsz"],
        )

    device = torch.device(f"cuda:{device}" if str(device).isdigit() else device)
    torch.manual_seed(config["seed"])
    model.to(device)
    loss_fn = CenterVotingLoss(
        offset_weight=config["offset_weight"], focal_gamma=config["focal_gamma"]
    )
    optimizer = _build_optimizer(model, config)
    scheduler = LambdaLR(
        optimizer,
        lr_lambda=partial(
            _lr_factor,
            epochs=config["epochs"],
            warmup=config["warmup_epochs"],
            min_ratio=config["min_lr_ratio"],
        ),
    )
    trainer = CenterTrainer(
        model,
        device=device,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        patience=config["patience"],
        accumulate=config["accumulate"],
        grad_clip=config["grad_clip"],
    )
    return trainer.fit(
        train_loader,
        val_loader,
        epochs=config["epochs"],
        output=Path(config["project"]) / config["name"],
        validation_metrics=validation_metrics,
    )
