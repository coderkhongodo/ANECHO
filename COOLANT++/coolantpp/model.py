"""COOLANT++ network (Fig. 2)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .concept_bank import ConceptBank
from .config import Config
from .encoders import TextEncoder, VisualEncoder
from .gcru import GCRU


@dataclass
class ModelOutput:
    logits: torch.Tensor  # (B, 2), index 1 = fake; softmax of Eq. (10) is left to the loss
    e_v: torch.Tensor
    e_t: torch.Tensor
    rec_v: torch.Tensor
    rec_t: torch.Tensor
    r: torch.Tensor
    log_alpha_v: Optional[torch.Tensor] = None  # None when concept_bank = none
    log_alpha_t: Optional[torch.Tensor] = None
    log_gate: Optional[torch.Tensor] = None  # None when fusion != gcru


class COOLANTPlusPlus(nn.Module):
    def __init__(self, cfg: Config, visual: nn.Module, text: nn.Module):
        super().__init__()
        self.amp = cfg.amp
        self.fusion = cfg.fusion
        self.normalize = cfg.normalize
        self.visual, self.text = visual, text
        if cfg.freeze_visual:
            visual.requires_grad_(False)
        if cfg.freeze_text:
            text.requires_grad_(False)

        # "Separate fully connected layers project the encoder outputs into R^d."
        self.drop_v, self.drop_t = nn.Dropout(cfg.dropout), nn.Dropout(cfg.dropout)
        self.proj_v = nn.Linear(visual.out_dim, cfg.dim)
        self.proj_t = nn.Linear(text.out_dim, cfg.dim)

        self.bank = None
        if cfg.concept_bank != "none":
            self.bank = ConceptBank(cfg.num_concepts, cfg.dim, cfg.tau,
                                    learnable=cfg.concept_bank == "learned",
                                    normalize=cfg.normalize)
        self.gcru = None
        self.interaction = None
        if cfg.fusion == "gcru":
            self.gcru = GCRU(cfg.dim, cfg.num_concepts if self.bank is not None else 0,
                             cfg.mlp_hidden, cfg.descriptor_dim, cfg.dropout)
        elif cfg.fusion == "mean":  # Eq. (6) kept, gate replaced by a constant 1/3
            self.interaction = nn.Linear(3 * cfg.dim, cfg.dim)

        self.drop_r = nn.Dropout(cfg.dropout)
        self.classifier = nn.Linear(2 * cfg.dim if cfg.fusion == "concat" else cfg.dim, 2)

    def train(self, mode: bool = True):
        """Frozen encoders stay in eval mode so BatchNorm/Dropout do not drift."""
        super().train(mode)
        for module in (self.visual, self.text):
            params = list(module.parameters())
            if params and not any(p.requires_grad for p in params):
                module.eval()
        return self

    def backbone_parameters(self):
        return list(self.visual.parameters()) + list(self.text.parameters())

    def forward(self, image: torch.Tensor, input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                token_type_ids: Optional[torch.Tensor] = None) -> ModelOutput:
        with torch.autocast(device_type=image.device.type, dtype=torch.bfloat16,
                            enabled=self.amp):
            f_v = self.visual(image)
            f_t = self.text(input_ids, attention_mask, token_type_ids)
        # tau = 0.07 makes the assignment logits large: keep everything below in fp32.
        e_v = self.proj_v(self.drop_v(f_v.float()))
        e_t = self.proj_t(self.drop_t(f_t.float()))
        if self.normalize == "unit":
            e_v, e_t = F.normalize(e_v, dim=-1), F.normalize(e_t, dim=-1)

        log_alpha_v = log_alpha_t = alpha_v = alpha_t = None
        rec_v, rec_t = e_v, e_t
        if self.bank is not None:
            log_alpha_v, alpha_v, rec_v = self.bank(e_v)
            log_alpha_t, alpha_t, rec_t = self.bank(e_t)

        log_gate = None
        if self.fusion == "gcru":
            log_gate, _, _, r = self.gcru(rec_v, rec_t, alpha_v, alpha_t)
        elif self.fusion == "mean":
            h_f = torch.relu(self.interaction(torch.cat([rec_v, rec_t, rec_v * rec_t], -1)))
            r = (rec_v + rec_t + h_f) / 3
        else:
            r = torch.cat([rec_v, rec_t], dim=-1)

        return ModelOutput(self.classifier(self.drop_r(r)), e_v, e_t, rec_v, rec_t, r,
                           log_alpha_v, log_alpha_t, log_gate)


def build_model(cfg: Config) -> COOLANTPlusPlus:
    return COOLANTPlusPlus(cfg, VisualEncoder(cfg.visual_encoder, cfg.pretrained),
                           TextEncoder(cfg.text_encoder, cfg.pretrained, cfg.text_pooling))
