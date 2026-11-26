"""Modality-specific encoders. Each returns pooled features and exposes ``out_dim``."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torchvision
from transformers import AutoConfig, AutoModel

VISUAL = ("resnet18", "resnet34", "resnet50", "resnet101", "vit_b_16")


class VisualEncoder(nn.Module):
    def __init__(self, name: str = "resnet50", pretrained: bool = True):
        super().__init__()
        if name not in VISUAL:
            raise ValueError(f"visual_encoder={name!r}, expected one of {VISUAL}")
        # resnet50/101 "DEFAULT" are the V2 recipes; V1 is the classic ImageNet checkpoint.
        net = getattr(torchvision.models, name)(weights="IMAGENET1K_V1" if pretrained else None)
        if name.startswith("resnet"):
            self.out_dim = net.fc.in_features
            net.fc = nn.Identity()
        else:
            self.out_dim = net.heads.head.in_features
            net.heads = nn.Identity()
        self.net = net

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.net(image)


class TextEncoder(nn.Module):
    def __init__(self, name: str = "bert-base-chinese", pretrained: bool = True,
                 pooling: str = "cls", hf_config=None):
        super().__init__()
        self.pooling = pooling
        config = hf_config if hf_config is not None else AutoConfig.from_pretrained(name)
        # BERT's tanh pooler is never used here; leaving it out avoids dead parameters.
        kwargs = {"add_pooling_layer": False} if config.model_type in ("bert", "roberta") else {}
        if pretrained:
            self.net = AutoModel.from_pretrained(name, **kwargs)
        else:
            self.net = AutoModel.from_config(config, **kwargs)
        self.out_dim = config.hidden_size

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                token_type_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        kwargs = {} if token_type_ids is None else {"token_type_ids": token_type_ids}
        hidden = self.net(input_ids=input_ids, attention_mask=attention_mask,
                          **kwargs).last_hidden_state
        if self.pooling == "cls":
            return hidden[:, 0]
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
