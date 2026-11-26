from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass
from typing import Optional, Sequence

import yaml

from coolantpp.config import _coerce, parse_overrides

CHOICES = {"val_by": ("random", "event"), "text_pooling": ("cls", "mean"), "mate": ("echo", "self"),
           "modality": ("both", "text", "image"), "text_form": ("raw", "neutral", "dual"), "evidence": ("none", "stack", "offset", "joint")}


@dataclass
class Config:
    # --- data and base model: identical to COOLANT++ (encoders, projections, optimiser) with a linear head ---
    manifest: str = "data/weibo/manifest_echo.jsonl"
    image_root: Optional[str] = None
    image_size: int = 224
    max_tokens: int = 512
    val_ratio: float = 0.1
    val_by: str = "event"  # "event" holds the echo group (Weibo) or the event (Twitter)
    selection: str = "val"
    visual_encoder: str = "resnet50"
    text_encoder: str = "bert-base-chinese"
    text_pooling: str = "cls"
    pretrained: bool = True
    dim: int = 768
    dropout: float = 0.3

    # --- ECHO ---
    beta: float = 1.0  # exponent of the echo weights; 0 = ordinary training
    echo_threshold: float = 0.4
    echo_text: bool = True
    echo_image: bool = True
    consistency: float = 0.0  # agreement between a post and a random member of its echo group
    mate: str = "echo"  # "self" pairs a post with itself (two dropout draws): the control without echoes
    ema: float = 0.0

    # --- out-of-echo evidence ---
    evidence: str = "none"  # stack: combined on validation; offset: the network learns the residual; joint: extra input
    exclude: bool = True  # False = naive retrieval, a training post may use its own echoes (ablation)
    neighbours: int = 20

    # --- diagnosis ---
    modality: str = "both"
    # "neutral" removes every form marker: brackets, punctuation, @, #, links, emoji. "dual": one network reads both.
    text_form: str = "raw"
    trace: bool = False  # development folds only: held-out logits after every epoch

    # --- optimisation, as for COOLANT++ ---
    lr: float = 1e-3
    backbone_lr: float = 2e-5
    batch_size: int = 64
    epochs: int = 50
    patience: int = 10
    amp: bool = True
    dev: bool = False
    seed: int = 1
    output_dir: str = "outputs/echo"

    def __post_init__(self):
        for name, allowed in CHOICES.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name}={getattr(self, name)!r}, expected one of {allowed}")
        if not 0 <= self.beta <= 1:
            raise ValueError("beta must lie in [0, 1]")
        if self.trace and "dev" not in os.path.basename(self.manifest):
            raise ValueError("trace reads the held-out posts every epoch: development folds only")


def build_config(values: dict) -> Config:
    fields = {f.name: f for f in dataclasses.fields(Config)}
    unknown = sorted(set(values) - set(fields))
    if unknown:
        raise KeyError(f"unknown config keys: {unknown}")
    return Config(**{k: _coerce(fields[k], v) for k, v in values.items()})


def load_config(path: Optional[str] = None, overrides: Sequence[str] = ()) -> Config:
    values = {}
    if path:
        with open(path, encoding="utf-8") as f:
            values = yaml.safe_load(f) or {}
    values.update(parse_overrides(overrides))
    return build_config(values)
