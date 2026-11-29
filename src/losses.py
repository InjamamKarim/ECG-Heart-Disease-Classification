"""Loss functions for imbalanced multi-label ECG classification."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiLabelFocalLoss(nn.Module):
    """Multi-label Focal Loss built on top of BCEWithLogitsLoss."""

    def __init__(
        self,
        gamma: float = 2.0,
        pos_weight: torch.Tensor | None = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight)
        else:
            self.pos_weight = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=self.pos_weight,
            reduction="none",
        )
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        focal_weight = (1.0 - pt) ** self.gamma
        loss = focal_weight * bce_loss

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def build_loss(
    loss_type: str = "weighted_bce",
    pos_weight: torch.Tensor | None = None,
    focal_gamma: float = 2.0,
) -> nn.Module:
    """Create the configured multi-label loss function."""
    loss_type = loss_type.lower()
    if loss_type == "bce":
        return nn.BCEWithLogitsLoss()
    if loss_type == "weighted_bce":
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    if loss_type == "focal":
        return MultiLabelFocalLoss(gamma=focal_gamma, pos_weight=pos_weight)
    raise ValueError(f"Unsupported loss_type: {loss_type!r}. Choose 'bce', 'weighted_bce', or 'focal'.")
