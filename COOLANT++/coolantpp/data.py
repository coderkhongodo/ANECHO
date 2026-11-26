"""Manifest-based dataset.

A manifest is a JSONL file with one post per line:
  id, text, label (1 = fake, 0 = real), split ("train"/"test"),
  image (path relative to image_root, or null), event (str or null),
  timestamp (unix seconds or null)
"""
from __future__ import annotations

import json
import os
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True  # both benchmarks contain truncated JPEGs

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def read_manifest(path: str) -> List[dict]:
    records, seen = [], set()
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["label"] not in (0, 1) or rec["split"] not in ("train", "test"):
                raise ValueError(f"{path}:{n}: bad label or split")
            if rec["id"] in seen:
                raise ValueError(f"{path}:{n}: duplicate id {rec['id']!r}")
            seen.add(rec["id"])
            records.append(rec)
    return records


def write_manifest(path: str, records: List[dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def holdout(records: List[dict], ratio: float, by: str, seed: int) -> Tuple[List[dict], List[dict]]:
    """Split records into (kept, held out).

    random: label-stratified; event: no event appears on both sides; time: held out = latest.
    """
    if by == "random":
        groups = defaultdict(list)
        for rec in records:
            groups[rec["label"]].append(rec)
        held = set()
        rng = random.Random(seed)
        for label in sorted(groups):
            ids = sorted(rec["id"] for rec in groups[label])
            rng.shuffle(ids)
            held.update(ids[:round(len(ids) * ratio)])
    elif by == "event":
        if any(rec.get("event") is None for rec in records):
            raise ValueError("event split: some records have no 'event'")
        groups = defaultdict(list)
        for rec in records:
            groups[rec["event"]].append(rec["id"])
        label = {rec["id"]: rec["label"] for rec in records}
        target = len(records) * ratio
        # Many events carry a single label. Retry with the next seed until both sides have both
        # classes, otherwise the held-out part cannot be used to select anything.
        for attempt in range(200):
            order = sorted(groups)
            random.Random(seed + attempt).shuffle(order)
            held = set()
            for event in order:
                # Take an event only if that brings the held-out size closer to the target.
                if abs(len(held) + len(groups[event]) - target) < abs(len(held) - target):
                    held.update(groups[event])
            if len({label[i] for i in held}) == len({label[i] for i in label if i not in held}) == 2:
                break
        else:
            raise ValueError("event split: no draw leaves both classes on both sides")
    elif by == "time":
        if any(rec.get("timestamp") is None for rec in records):
            raise ValueError("time split: some records have no 'timestamp'")
        ordered = sorted(records, key=lambda rec: (rec["timestamp"], rec["id"]))
        n_kept = len(ordered) - round(len(ordered) * ratio)
        held = {rec["id"] for rec in ordered[n_kept:]}
    else:
        raise ValueError(f"unknown split protocol {by!r}")

    kept = [rec for rec in records if rec["id"] not in held]
    out = [rec for rec in records if rec["id"] in held]
    if not kept or not out:
        raise ValueError(f"{by} split left one side empty")
    return kept, out


class NewsDataset(Dataset):
    def __init__(self, records: List[dict], image_root: str, image_size: int = 224):
        self.records, self.image_root, self.image_size = records, image_root, image_size
        # "Images are resized to 224 x 224"; the paper mentions no augmentation.
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def __len__(self) -> int:
        return len(self.records)

    def load_image(self, rel: Optional[str]) -> torch.Tensor:
        if rel is None:  # zeros after normalisation = a flat mean-colour image
            return torch.zeros(3, self.image_size, self.image_size)
        path = os.path.join(self.image_root, rel)
        try:
            with Image.open(path) as img:
                if img.mode in ("P", "LA"):
                    img = img.convert("RGBA")
                return self.transform(img.convert("RGB"))
        except Exception as exc:
            raise RuntimeError(f"cannot read image {path}") from exc

    def __getitem__(self, i: int) -> dict:
        rec = self.records[i]
        return {"id": rec["id"], "text": rec["text"], "label": rec["label"],
                "image": self.load_image(rec.get("image"))}


class Collator:
    """Tokenises per batch: truncation at max_tokens, padding to the longest post."""

    def __init__(self, tokenizer, max_tokens: int = 512):
        self.tokenizer = tokenizer
        self.max_tokens = min(max_tokens, tokenizer.model_max_length)

    def __call__(self, items: List[dict]) -> Dict[str, object]:
        enc = self.tokenizer([it["text"] for it in items], padding=True, truncation=True,
                             max_length=self.max_tokens, return_tensors="pt")
        inputs = {"image": torch.stack([it["image"] for it in items])}
        for key in ("input_ids", "attention_mask", "token_type_ids"):
            if key in enc:
                inputs[key] = enc[key]
        return {"ids": [it["id"] for it in items], "inputs": inputs,
                "label": torch.tensor([it["label"] for it in items], dtype=torch.long)}
