"""Gated Cross-modal Reasoning Unit, Eqs. (6)-(9)."""
from __future__ import annotations

from typing import NamedTuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class GateOutput(NamedTuple):
    log_gate: torch.Tensor  # (B, 3)
    gate: torch.Tensor  # (B, 3) in the order g_v, g_t, g_f, Eq. (8)
    h_f: torch.Tensor  # (B, d) Eq. (6)
    r: torch.Tensor  # (B, d) Eq. (9)


def _mlp(in_dim: int, hidden: int, out_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(hidden, out_dim))


class GCRU(nn.Module):
    """``num_concepts=0`` drops alpha and sim from Eq. (7) (the "w/o CA" ablation)."""

    def __init__(self, dim: int, num_concepts: int, hidden: int, descriptor_dim: int,
                 dropout: float):
        super().__init__()
        self.num_concepts = num_concepts
        modality_in = dim + (num_concepts + 1 if num_concepts else 0)
        self.interaction = nn.Linear(3 * dim, dim)  # W_f, b_f
        self.mlp_v = _mlp(modality_in, hidden, descriptor_dim, dropout)
        self.mlp_t = _mlp(modality_in, hidden, descriptor_dim, dropout)
        self.mlp_f = _mlp(dim, hidden, descriptor_dim, dropout)
        self.gate = nn.Linear(3 * descriptor_dim, 3)  # W_g, b_g

    def forward(self, rec_v: torch.Tensor, rec_t: torch.Tensor,
                alpha_v: Optional[torch.Tensor] = None,
                alpha_t: Optional[torch.Tensor] = None) -> GateOutput:
        h_f = F.relu(self.interaction(torch.cat([rec_v, rec_t, rec_v * rec_t], dim=-1)))

        in_v, in_t = rec_v, rec_t
        if self.num_concepts:
            sim = F.cosine_similarity(alpha_v, alpha_t, dim=-1).unsqueeze(-1)
            in_v = torch.cat([rec_v, alpha_v, sim], dim=-1)
            in_t = torch.cat([rec_t, alpha_t, sim], dim=-1)
        c = torch.cat([self.mlp_v(in_v), self.mlp_t(in_t), self.mlp_f(h_f)], dim=-1)

        log_gate = F.log_softmax(self.gate(c), dim=-1)
        gate = log_gate.exp()
        r = gate[:, 0:1] * rec_v + gate[:, 1:2] * rec_t + gate[:, 2:3] * h_f
        return GateOutput(log_gate, gate, h_f, r)
