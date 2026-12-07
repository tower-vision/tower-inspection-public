"""Pérdida de clasificación y regresión para los votos de centro."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class CenterVotingLoss(nn.Module):
    """Combina BCE focal balanceada y Smooth L1 sobre los offsets positivos."""

    def __init__(self, offset_weight: float = 1.0, focal_gamma: float = 0.0) -> None:
        super().__init__()
        self.offset_weight = offset_weight
        self.focal_gamma = focal_gamma

    def forward(
        self,
        predictions: tuple[Tensor, Tensor],
        valid: Tensor,
        positive: Tensor,
        targets: Tensor,
    ) -> Tensor:
        logits, offsets = predictions
        logits = logits[:, 0]
        errors = F.binary_cross_entropy_with_logits(
            logits, positive.to(logits.dtype), reduction="none"
        )
        if self.focal_gamma:
            # exp(-BCE) es la probabilidad asignada a la clase correcta.
            errors = errors * (-torch.expm1(-errors)).pow(self.focal_gamma)

        negative = valid & ~positive
        positive_count = positive.sum().clamp_min(1)
        negative_count = negative.sum().clamp_min(1)
        positive_score_loss = (errors * positive).sum() / positive_count
        negative_score_loss = (errors * negative).sum() / negative_count
        score_loss = positive_score_loss + negative_score_loss

        regression = F.smooth_l1_loss(offsets, targets, reduction="none")
        offset_loss_sum = (regression * positive[:, None]).sum()
        # Cada celda positiva aporta dos coordenadas (x, y).
        offset_count = 2 * positive_count

        return score_loss + self.offset_weight * offset_loss_sum / offset_count
