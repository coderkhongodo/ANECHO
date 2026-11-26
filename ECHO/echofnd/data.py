"""Posts held in memory: token ids and uint8 images (cached on disk once per manifest)."""
from __future__ import annotations

import hashlib
import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from coolantpp.data import IMAGENET_MEAN, IMAGENET_STD


def neutral(text: str) -> str:
    """Words only: links, mentions, punctuation, brackets, hashtags and emoji are dropped."""
    text = re.sub(r"https?://\S+|[OL](?:网页链接|[\u4e00-\u9fff]{0,2}视频)|@\S+", " ", text)
    sep = "，" if re.search(r"[\u4e00-\u9fff]", text) else " "
    return re.sub(r"[\W_]+", sep, text).strip(sep)


def load_images(records: List[dict], root: str, size: int) -> torch.Tensor:
    """(N, 3, size, size) uint8. A missing image becomes the ImageNet mean colour, as in COOLANT++."""
    key = hashlib.sha1("\n".join(f"{r['id']}|{r.get('image')}" for r in records).encode()).hexdigest()
    path = os.path.join(root, f".cache_{size}_{key[:16]}.npy")
    if os.path.exists(path):
        return torch.from_numpy(np.load(path))
    resize = transforms.Resize((size, size))
    blank = (np.array(IMAGENET_MEAN) * 255).round().astype(np.uint8)
    out = np.empty((len(records), 3, size, size), dtype=np.uint8)

    def one(i):
        rel = records[i].get("image")
        if rel is None:
            out[i] = blank[:, None, None]
            return
        with Image.open(os.path.join(root, rel)) as img:
            if img.mode in ("P", "LA"):
                img = img.convert("RGBA")
            out[i] = np.asarray(resize(img.convert("RGB"))).transpose(2, 0, 1)

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(one, range(len(records))))
    np.save(path, out)
    return torch.from_numpy(out)


class Posts:
    """All posts of one split list, indexable by integer positions."""

    def __init__(self, records: List[dict], tokenizer, cfg, root: str):
        self.records = records
        self.label = torch.tensor([r["label"] for r in records], dtype=torch.float32)
        self.image = load_images(records, root, cfg.image_size)
        limit = min(cfg.max_tokens, tokenizer.model_max_length)
        forms = {"raw": [str], "neutral": [neutral], "dual": [str, neutral]}[cfg.text_form]
        self.tokens = [[torch.tensor(x) for x in tokenizer([form(r["text"]) for r in records], truncation=True,
                                                           max_length=limit)["input_ids"]] for form in forms]
        self.pad = tokenizer.pad_token_id
        self.z = self.offset = self.score = None  # evidence, see engine.attach_evidence

    def __len__(self):
        return len(self.records)

    def batch(self, idx: torch.Tensor, device) -> Dict[str, torch.Tensor]:
        ids, masks = [], []
        for tokens in self.tokens:
            seqs = [tokens[i] for i in idx.tolist()]
            x = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=self.pad)
            mask = torch.zeros_like(x)
            for row, t in enumerate(seqs):
                mask[row, :len(t)] = 1
            ids.append(x.to(device))
            masks.append(mask.to(device))
        image = self.image[idx].to(device, non_blocking=True).float().div_(255)
        mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
        out = {"image": (image - mean) / std, "input_ids": ids, "attention_mask": masks}
        if self.z is not None:
            out["z"] = self.z[idx].to(device)
        return out


