"""Flat experiment configuration: YAML file + ``key=value`` overrides.

Fields marked [paper] take their value from the paper / Supplementary Table S2.
Fields marked [choice] are not specified by the paper; see README.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Optional, Sequence

import yaml

CHOICES = {
    "val_by": ("random", "event", "time"),
    "text_pooling": ("cls", "mean"),
    "normalize": ("unit", "none"),
    "concept_bank": ("learned", "random", "none"),
    "fusion": ("gcru", "mean", "concat"),
    "consistency": ("sym_kl", "js", "mse"),
    "mode": ("joint", "staged_frozen", "staged_finetune"),
    "selection": ("val", "test", "last"),
}


@dataclass
class Config:
    # --- data ---
    manifest: str = "data/weibo/manifest.jsonl"
    image_root: Optional[str] = None  # None: folder of the manifest
    image_size: int = 224  # [paper]
    max_tokens: int = 512  # [paper]
    val_ratio: float = 0.1  # [choice] carved out of the training split
    val_by: str = "random"  # [choice]
    num_workers: int = 4

    # --- encoders ---
    visual_encoder: str = "resnet50"  # [paper]
    text_encoder: str = "bert-base-chinese"  # [paper: BERT-base] checkpoint is [choice]
    text_pooling: str = "cls"  # [choice]
    pretrained: bool = True
    freeze_visual: bool = False  # [paper] encoders are trained jointly
    freeze_text: bool = False  # [paper]

    # --- model ---
    dim: int = 768  # d [paper]
    num_concepts: int = 64  # K [paper]
    tau: float = 0.07  # tau_c [paper]
    dropout: float = 0.3  # [paper] placement is [choice]
    mlp_hidden: int = 256  # [choice] hidden width of the MLPs in Eq. (7)
    descriptor_dim: int = 128  # [choice] size of c^v, c^t, c^f
    # [choice] "unit": e^v, e^t and p_k have unit length, the usual companion of tau = 0.07.
    # "none": Eq. (1) exactly as printed; it collapsed to one prototype in our checks (README).
    normalize: str = "unit"
    concept_bank: str = "learned"
    fusion: str = "gcru"

    # --- objective, Eq. (13) ---
    lambda_ca: float = 0.2  # [paper]
    lambda_cc: float = 1.0  # [paper] implicit weight of L_CC in Eq. (5); 0 = "w/o L_CC"
    lambda_rf: float = 0.1  # [paper]
    lambda_reg: float = 0.1  # [paper]
    beta: float = 0.5  # [paper]
    consistency: str = "sym_kl"  # [paper]

    # --- optimisation ---
    mode: str = "joint"  # [paper]
    stage1_epochs: int = 5  # [choice] only used by the staged modes
    lr: float = 1e-3  # [paper]
    backbone_lr: Optional[float] = 2e-5  # [choice] None: same as lr (paper, read literally)
    batch_size: int = 64  # [paper]
    epochs: int = 50  # [paper]
    patience: int = 10  # [choice] 0 disables early stopping
    grad_clip: float = 0.0  # [choice] 0 disables clipping
    amp: bool = False  # bf16 autocast for the encoders only
    selection: str = "val"  # [choice] which split picks the best epoch
    seed: int = 1  # [paper] seeds 1-3
    output_dir: str = "outputs/run"

    def __post_init__(self):
        for name, allowed in CHOICES.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name}={getattr(self, name)!r}, expected one of {allowed}")
        if self.tau <= 0:
            raise ValueError("tau must be positive")
        if self.concept_bank == "none" and self.mode != "joint":
            raise ValueError("staged modes need a concept bank")
        if self.concept_bank == "random" and self.mode != "joint":
            raise ValueError("staged modes train the bank; concept_bank=random never does")
        if self.selection == "val" and not 0 < self.val_ratio < 1:
            raise ValueError("selection=val needs 0 < val_ratio < 1")


def _coerce(field: dataclasses.Field, value):
    kind = str(field.type)
    if value is None:
        if "Optional" not in kind:
            raise ValueError(f"{field.name} cannot be null")
        return None
    if "bool" in kind:
        if not isinstance(value, bool):
            raise ValueError(f"{field.name} must be true or false, got {value!r}")
        return value
    if isinstance(value, bool):
        raise ValueError(f"{field.name} does not take a boolean")
    # YAML 1.1 reads "1e-3" as a string, hence the explicit conversion.
    if "float" in kind:
        return float(value)
    if "int" in kind:
        if isinstance(value, float) and not value.is_integer():
            raise ValueError(f"{field.name} must be an integer, got {value!r}")
        return int(value)
    return str(value)


def build_config(values: dict) -> Config:
    fields = {f.name: f for f in dataclasses.fields(Config)}
    unknown = sorted(set(values) - set(fields))
    if unknown:
        raise KeyError(f"unknown config keys: {unknown}")
    return Config(**{k: _coerce(fields[k], v) for k, v in values.items()})


def parse_overrides(overrides: Sequence[str]) -> dict:
    values = {}
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override must look like key=value, got {item!r}")
        values[key] = yaml.safe_load(raw)
    return values


def load_config(path: Optional[str] = None, overrides: Sequence[str] = ()) -> Config:
    values = {}
    if path:
        with open(path, encoding="utf-8") as f:
            values = yaml.safe_load(f) or {}
    values.update(parse_overrides(overrides))
    return build_config(values)
