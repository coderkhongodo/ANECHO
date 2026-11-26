"""Frozen features of the two encoders every compared method uses (ResNet-50 ImageNet-V1, BERT-base). No fine-tuning."""
from __future__ import annotations

import hashlib
import os
import re
from typing import Dict, List

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from coolantpp.data import IMAGENET_MEAN, IMAGENET_STD


def neutral(text: str) -> str:
    """Words only: links, mentions, punctuation, brackets, hashtags and emoji are dropped."""
    text = re.sub(r"https?://\S+|[OL](?:网页链接|[一-鿿]{0,2}视频)|@\S+", " ", text)
    sep = "，" if re.search(r"[一-鿿]", text) else " "
    return re.sub(r"[\W_]+", sep, text).strip(sep)


def form(text: str) -> List[float]:
    """How a text is written, not what it says: length, brackets, punctuation, quotes, mentions, digits, emoji."""
    n, head = max(len(text), 1), re.search(r"【(.*?)】", text)
    count = [text.count(c) for c in "！？#@…“《\"~ "]
    ascii_count = [text.count(c) for c in "!?:"]
    words = re.findall(r"\w+", text)
    return [text.startswith("【"), head is not None, len(head.group(1)) if head else 0, np.log1p(n),
            *(np.log1p(c) for c in count), *(np.log1p(c) for c in ascii_count),
            text.count("，") / n, text.count("。") / n, text.count(",") / n, text.count(".") / n,
            len(re.findall(r"\d", text)) / n, len(re.findall(r"[A-Za-z]", text)) / n,
            len(re.findall(r"[A-Z]", text)) / n, len(re.findall(r"https?://", text)),
            len(re.findall(r"[\U0001F000-\U0001FFFF☀-➿]", text)),
            float(np.mean([len(w) for w in words])) if words else 0.0]


@torch.no_grad()
def text_features(texts: List[str], name: str, device, model=None, tok=None, batch=64, max_len=256) -> np.ndarray:
    """(n, 5, d): mean-pooled layers 1/3, 2/3, 5/6 and last, and [CLS] of the last layer."""
    from transformers import AutoModel, AutoTokenizer
    tok = tok or AutoTokenizer.from_pretrained(name)
    model = (model or AutoModel.from_pretrained(name)).to(device).eval()
    depth, out = model.config.num_hidden_layers, []
    pick = [max(1, round(depth * r)) for r in (1 / 3, 2 / 3, 5 / 6, 1)]
    for i in range(0, len(texts), batch):
        enc = tok([t or "." for t in texts[i:i + batch]], truncation=True, max_length=max_len, padding=True,
                  return_tensors="pt").to(device)
        hidden = model(**enc, output_hidden_states=True).hidden_states
        mask = enc["attention_mask"][..., None].float()
        mean = [(hidden[k].float() * mask).sum(1) / mask.sum(1) for k in pick]
        out.append(torch.stack(mean + [hidden[-1][:, 0].float()], 1).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def image_features(images: List, root: str, device, net=None, size=224, batch=64) -> Dict[str, np.ndarray]:
    """Per post: channel mean and standard deviation of stages 2, 3 and 4 (zeros without an image)."""
    import torchvision
    net = (net or torchvision.models.resnet50(weights="IMAGENET1K_V1")).to(device).eval()
    prep = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                               transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def load(name):
        with Image.open(os.path.join(root, name)) as img:
            return prep((img.convert("RGBA") if img.mode in ("P", "LA") else img).convert("RGB"))

    names = sorted({x for x in images if x is not None})
    feats = {k: {} for k in ("stage2", "stage3", "stage4")}
    for i in range(0, len(names), batch):
        x = torch.stack([load(n) for n in names[i:i + batch]]).to(device)
        x = net.layer1(net.maxpool(net.relu(net.bn1(net.conv1(x)))))
        for k, layer in zip(feats, (net.layer2, net.layer3, net.layer4)):
            x = layer(x)
            f = torch.cat([x.mean((2, 3)), x.std((2, 3), correction=0)], 1).cpu().numpy()
            feats[k].update(zip(names[i:i + batch], f))
    dim = {k: len(next(iter(v.values()))) if v else 1 for k, v in feats.items()}
    return {k: np.stack([v[x] if x is not None else np.zeros(dim[k], np.float32) for x in images])
            for k, v in feats.items()}


def extract(records: List[dict], root: str, text_encoder: str, device, cache_dir=None, **models) -> Dict[str, np.ndarray]:
    """All frozen features of ``records`` (labels are never read); cached on disk."""
    key = hashlib.sha1(("v1|" + text_encoder + "|" + "\n".join(
        f"{r['id']}|{r.get('image')}|{r['text']}" for r in records)).encode()).hexdigest()[:16]
    path = os.path.join(cache_dir, f"features_{key}.npz") if cache_dir else None
    if path and os.path.exists(path):
        return dict(np.load(path))
    texts, t = [r["text"] for r in records], models.get("text", {})
    raw = text_features(texts, text_encoder, device, **t)
    neu = text_features([neutral(x) for x in texts], text_encoder, device, **t)
    img = image_features([r.get("image") for r in records], root, device, **models.get("image", {}))
    out = {**{f"raw{k}": raw[:, k] for k in range(raw.shape[1])}, **{f"neutral{k}": neu[:, k] for k in (1, 3)}, **img,
           "form": np.array([form(x) for x in texts], np.float32),
           "has_image": np.array([r.get("image") is not None for r in records])}
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez(path, **out)
    return out
