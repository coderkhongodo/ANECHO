"""Cross-modal Concept Bank, Eqs. (1)-(2)."""
from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConceptOutput(NamedTuple):
    log_alpha: torch.Tensor  # (B, K) log assignment, kept in log space for a stable KL
    alpha: torch.Tensor  # (B, K) Eq. (1)
    reconstruction: torch.Tensor  # (B, d) Eq. (2)


class ConceptBank(nn.Module):
    """K prototypes shared by both modalities."""

    def __init__(self, num_concepts: int, dim: int, tau: float,
                 learnable: bool = True, normalize: str = "unit"):
        super().__init__()
        self.tau = tau
        self.normalize = normalize
        prototypes = torch.empty(num_concepts, dim)
        nn.init.normal_(prototypes, std=dim ** -0.5)  # E[||p_k||^2] = 1
        self.prototypes = nn.Parameter(prototypes, requires_grad=learnable)

    def forward(self, e: torch.Tensor) -> ConceptOutput:
        """``e`` is expected to be unit length already when normalize == "unit"."""
        p = F.normalize(self.prototypes, dim=-1) if self.normalize == "unit" else self.prototypes
        log_alpha = F.log_softmax(e @ p.t() / self.tau, dim=-1)
        alpha = log_alpha.exp()
        return ConceptOutput(log_alpha, alpha, alpha @ p)
