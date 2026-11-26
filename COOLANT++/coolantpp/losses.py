"""Training objective, Eqs. (3)-(5) and (11)-(13). Every term is averaged over the batch."""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F

from .config import Config
from .model import ModelOutput


def symmetric_kl(log_a: torch.Tensor, log_b: torch.Tensor) -> torch.Tensor:
    """KL(a||b) + KL(b||a) per sample, Eq. (3)."""
    return ((log_a.exp() - log_b.exp()) * (log_a - log_b)).sum(-1)


def jensen_shannon(log_a: torch.Tensor, log_b: torch.Tensor) -> torch.Tensor:
    log_m = torch.logaddexp(log_a, log_b) - math.log(2)
    return 0.5 * ((log_a.exp() * (log_a - log_m)).sum(-1)
                  + (log_b.exp() * (log_b - log_m)).sum(-1))


def assignment_mse(log_a: torch.Tensor, log_b: torch.Tensor) -> torch.Tensor:
    return (log_a.exp() - log_b.exp()).pow(2).mean(-1)


CONSISTENCY = {"sym_kl": symmetric_kl, "js": jensen_shannon, "mse": assignment_mse}


def reconstruction(e: torch.Tensor, rec: torch.Tensor) -> torch.Tensor:
    """Squared Euclidean distance per sample (sum over d, not mean), Eq. (4)."""
    return (e - rec).pow(2).sum(-1)


def gate_regularizer(log_gate: torch.Tensor, beta: float) -> torch.Tensor:
    """||g - 1/3||^2 - beta * H(g) per sample, Eq. (12)."""
    gate = log_gate.exp()
    entropy = -(gate * log_gate).sum(-1)
    return (gate - 1 / 3).pow(2).sum(-1) - beta * entropy


def compute_losses(out: ModelOutput, label: torch.Tensor, cfg: Config,
                   alignment_only: bool = False) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Returns (total, unweighted terms). ``alignment_only`` is stage 1 of staged training."""
    zero = out.logits.new_zeros(())
    l_cls = F.cross_entropy(out.logits, label)
    l_cc = l_rf = l_reg = zero
    if out.log_alpha_v is not None:
        l_cc = CONSISTENCY[cfg.consistency](out.log_alpha_v, out.log_alpha_t).mean()
        l_rf = (reconstruction(out.e_v, out.rec_v) + reconstruction(out.e_t, out.rec_t)).mean()
    if out.log_gate is not None:
        l_reg = gate_regularizer(out.log_gate, cfg.beta).mean()

    l_ca = cfg.lambda_cc * l_cc + cfg.lambda_rf * l_rf  # Eq. (5)
    total = l_ca if alignment_only else (
        l_cls + cfg.lambda_ca * l_ca + cfg.lambda_reg * l_reg)  # Eq. (13)
    terms = {"total": total, "cls": l_cls, "cc": l_cc, "rf": l_rf, "reg": l_reg}
    return total, {k: v.detach() for k, v in terms.items()}
