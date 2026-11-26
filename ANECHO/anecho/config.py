from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Optional, Sequence

import yaml

from coolantpp.config import _coerce, parse_overrides

CHOICES = {"groups": ("echo", "post", "random", "event")}


@dataclass
class Config:
    manifest: str = "../COOLANT++/data/weibo/manifest_echo.jsonl"
    image_root: Optional[str] = None
    text_encoder: str = "bert-base-chinese"
    views: str = "text,neutral,image,form,lexical"  # families (see kernels.FAMILIES) or single views
    cross: bool = False  # product kernels between the last text layer and every image stage
    # What is left out together while learning: echo groups (proposed), single posts (naive leave-one-out), random
    # groups with the echo sizes (control), or the events given in the manifest.
    groups: str = "echo"
    echo_threshold: float = 0.4
    echo_text: bool = True
    echo_image: bool = True
    learn: bool = True  # False: equal weights and default widths
    val_ratio: float = 0.0  # > 0: hold out whole echo groups, the same posts as the networks' validation set
    val_seed: int = 0  # 0 = the networks' validation split; other values give other held-out subsets ("seeds")
    cap: int = 0  # at most this many posts per image while learning (0 = all)
    steps: int = 60
    lr: float = 0.1
    seed: int = 1
    cache_dir: str = "cache"
    output_dir: str = "outputs/anecho"

    def __post_init__(self):
        for name, allowed in CHOICES.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name}={getattr(self, name)!r}, expected one of {allowed}")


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
