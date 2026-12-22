"""Binary segmentation losses operating on logits."""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import LossConfig


class DiceLoss(nn.Module):
    """Soft Dice loss averaged over the batch (computed per image)."""

    def __init__(self, eps: float = 1.0):
        super().__init__()
        self.eps = float(eps)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(logits)
        target = target.to(prob.dtype)
        dims = tuple(range(1, prob.dim()))
        inter = (prob * target).sum(dim=dims)
        denom = prob.sum(dim=dims) + target.sum(dim=dims)
        dice = (2.0 * inter + self.eps) / (denom + self.eps)
        return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    def __init__(self, dice_weight: float = 1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.dice_weight = float(dice_weight)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.bce(logits, target) + self.dice_weight * self.dice(logits, target)


def build_criterion(cfg: LossConfig) -> nn.Module:
    if cfg.name == "bce":
        return nn.BCEWithLogitsLoss()
    if cfg.name == "dice":
        return DiceLoss()
    if cfg.name == "bce_dice":
        return BCEDiceLoss(cfg.dice_weight)
    raise ValueError(f"unknown loss {cfg.name!r}")


__all__ = ["DiceLoss", "BCEDiceLoss", "build_criterion"]
