"""Losses for dense sin/cos phase component regression."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GradientLoss(nn.Module):
    def __init__(self, penalty: str = "l1"):
        super(GradientLoss, self).__init__()
        if penalty not in ("l1", "l2"):
            raise ValueError("penalty must be 'l1' or 'l2'.")
        self.penalty = penalty

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_dx = pred[..., :, 1:] - pred[..., :, :-1]
        pred_dy = pred[..., 1:, :] - pred[..., :-1, :]
        target_dx = target[..., :, 1:] - target[..., :, :-1]
        target_dy = target[..., 1:, :] - target[..., :-1, :]

        if self.penalty == "l1":
            loss_x = F.l1_loss(pred_dx, target_dx)
            loss_y = F.l1_loss(pred_dy, target_dy)
        else:
            loss_x = F.mse_loss(pred_dx, target_dx)
            loss_y = F.mse_loss(pred_dy, target_dy)
        return loss_x + loss_y


class TVLoss(nn.Module):
    def __init__(self, penalty: str = "l1"):
        super(TVLoss, self).__init__()
        if penalty not in ("l1", "l2"):
            raise ValueError("penalty must be 'l1' or 'l2'.")
        self.penalty = penalty

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dx = x[..., :, 1:] - x[..., :, :-1]
        dy = x[..., 1:, :] - x[..., :-1, :]
        if self.penalty == "l1":
            return dx.abs().mean() + dy.abs().mean()
        return dx.pow(2).mean() + dy.pow(2).mean()


class LaplacianLoss(nn.Module):
    def __init__(self, penalty: str = "l1"):
        super(LaplacianLoss, self).__init__()
        if penalty not in ("l1", "l2"):
            raise ValueError("penalty must be 'l1' or 'l2'.")
        self.penalty = penalty
        kernel = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]
        )
        self.register_buffer("kernel", kernel.view(1, 1, 3, 3))

    def _laplacian(self, x: torch.Tensor) -> torch.Tensor:
        c = x.size(1)
        weight = self.kernel.repeat(c, 1, 1, 1)
        return F.conv2d(x, weight, padding=1, groups=c)

    def forward(self, pred: torch.Tensor, target: torch.Tensor = None) -> torch.Tensor:
        pred_lap = self._laplacian(pred)
        if target is None:
            if self.penalty == "l1":
                return pred_lap.abs().mean()
            return pred_lap.pow(2).mean()

        target_lap = self._laplacian(target)
        if self.penalty == "l1":
            return F.l1_loss(pred_lap, target_lap)
        return F.mse_loss(pred_lap, target_lap)


class SinCosUnitNormLoss(nn.Module):
    def __init__(self, eps: float = 1e-6):
        super(SinCosUnitNormLoss, self).__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor) -> torch.Tensor:
        if pred.size(1) % 2 != 0:
            raise ValueError("Sin/cos unit-norm loss requires an even channel count.")
        b, c, h, w = pred.shape
        pairs = pred.view(b, c // 2, 2, h, w)
        norm_sq = pairs.pow(2).sum(dim=2).clamp_min(self.eps)
        return (norm_sq - 1.0).abs().mean()


class PhaseRegressionLoss(nn.Module):
    """Pixel L1 plus optional gradient, TV, Laplacian, and sin/cos norm terms."""

    def __init__(
        self,
        pixel_weight: float = 1.0,
        gradient_weight: float = 0.1,
        tv_weight: float = 0.0,
        laplacian_weight: float = 0.05,
        unit_norm_weight: float = 0.0,
    ):
        super(PhaseRegressionLoss, self).__init__()
        self.pixel_weight = pixel_weight
        self.gradient_weight = gradient_weight
        self.tv_weight = tv_weight
        self.laplacian_weight = laplacian_weight
        self.unit_norm_weight = unit_norm_weight

        self.gradient = GradientLoss("l1")
        self.tv = TVLoss("l1")
        self.laplacian = LaplacianLoss("l1")
        self.unit_norm = SinCosUnitNormLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = pred.new_tensor(0.0)
        if self.pixel_weight > 0:
            loss = loss + self.pixel_weight * F.l1_loss(pred, target)
        if self.gradient_weight > 0:
            loss = loss + self.gradient_weight * self.gradient(pred, target)
        if self.tv_weight > 0:
            loss = loss + self.tv_weight * self.tv(pred)
        if self.laplacian_weight > 0:
            loss = loss + self.laplacian_weight * self.laplacian(pred, target)
        if self.unit_norm_weight > 0:
            loss = loss + self.unit_norm_weight * self.unit_norm(pred)
        return loss
