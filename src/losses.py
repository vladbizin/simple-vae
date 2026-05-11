import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Literal

class ContinuousBernoulliLoss(nn.Module):
    """https://arxiv.org/abs/1907.06845"""
    def __init__(self, reduction: Literal["mean", "sum", "none"]):
        super().__init__()
        self.reduction = reduction

    @staticmethod
    def _log_c(x: torch.Tensor) -> torch.Tensor:
        x = torch.clamp(x, 1.e-6, 1. - 1.e-6)
        mask = torch.abs(x - 0.5) > 1.e-6
        res = torch.empty_like(x)
        res[mask] = 0.5 * torch.log( (torch.log(1 - x[mask]) - torch.log(x[mask])) / (1 - 2 * x[mask]) )
        res[~mask] = torch.log(torch.tensor(2.)) + torch.log(1. + torch.pow(1 - 2 * x[~mask], 2) / 3 ) # taylor expansion
        return res

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        bce_term = F.binary_cross_entropy(x, y, reduction=self.reduction)
        c_term = self._log_c(x)
        loss = bce_term - c_term

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss

class OptimalVarianceLoss(nn.Module):
    "https://arxiv.org/abs/2006.13202"
    def __init__(self, reduction: Literal["mean", "sum", "none"]):
        super().__init__()
        self.reduction = reduction

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        mse_loss = nn.functional.mse_loss(x, y, reduction="mean")
        log_sigma_opt = 0.5 * mse_loss.log()
        recon_loss = 0.5 * torch.pow((y - x) / log_sigma_opt.exp(), 2) + log_sigma_opt * torch.tensor(2 * torch.pi).sqrt().log()
        
        if self.reduction == "mean":
            return recon_loss.mean()
        elif self.reduction == "sum":
            return recon_loss.sum()
        else:
            return recon_loss
