"""Frozen features shared by every re-implemented baseline (the encoders every compared method uses).

text    BERT-base last layer: token states (n, L, d) float16 with their mask, and [CLS] (n, d)
image   ResNet-50 ImageNet-V1 at 224 px: layer-4 regions (n, 49, 2048) float16 and their mean (n, 2048)
dct     8x8 block DCT of the grey image, per frequency a 32-bin histogram of sign(c) log(1 + |c|): (n, 64, 32)
clip    (FND-CLIP only) CLIP text and image embeddings (n, 512)
Labels are never read. Arrays are cached as .npy files and memory-mapped.
"""
from __future__ import annotations

import hashlib
import os
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from scipy.fft import dctn
from torchvision import transforms

from coolantpp.data import IMAGENET_MEAN, IMAGENET_STD

SIZE = 224


def cache_key(records: List[dict], *names: str) -> str:
    text = "b1|" + "|".join(names) + "|" + "\n".join(f"{r['id']}|{r.get('image')}|{r['text']}" for r in records)
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def open_rgb(root: str, name: str) -> Image.Image:
    with Image.open(os.path.join(root, name)) as img:
        img = (img.convert("RGBA") if img.mode in ("P", "LA") else img).convert("RGB")
        return img.resize((SIZE, SIZE), Image.BILINEAR)


def dct_histogram(grey: np.ndarray, bins: int = 32) -> np.ndarray:
    """(64, bins): for each of the 64 DCT frequencies, the share of 8x8 blocks per value bin."""
    h, w = grey.shape[0] // 8 * 8, grey.shape[1] // 8 * 8
    blocks = grey[:h, :w].reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3)
    c = dctn(blocks, axes=(2, 3), norm="ortho").reshape(-1, 64)
    s = np.sign(c) * np.log1p(np.abs(c))
    idx = np.clip(((s + 8.0) / 16.0 * bins).astype(int), 0, bins - 1)
    out = np.zeros((64, bins), np.float32)
    np.add.at(out, (np.tile(np.arange(64), len(c)), idx.ravel()), 1.0)
    return out / len(c)


@torch.no_grad()
def text_features(texts: List[str], name: str, device, max_len: int = 192, batch: int = 64, model=None, tok=None):
    from transformers import AutoModel, AutoTokenizer
    tok = tok or AutoTokenizer.from_pretrained(name)
    model = (model or AutoModel.from_pretrained(name)).to(device).eval()
    n, d = len(texts), model.config.hidden_size
    tokens, mask = np.zeros((n, max_len, d), np.float16), np.zeros((n, max_len), bool)
    cls = np.zeros((n, d), np.float32)
    for i in range(0, n, batch):
        enc = tok([t or "." for t in texts[i:i + batch]], truncation=True, max_length=max_len,
                  padding="max_length", return_tensors="pt").to(device)
        h = model(**enc).last_hidden_state
        tokens[i:i + len(h)] = h.half().cpu().numpy()
        mask[i:i + len(h)] = enc["attention_mask"].bool().cpu().numpy()
        cls[i:i + len(h)] = h[:, 0].float().cpu().numpy()
    return tokens, mask, cls


def resnet50_regions() -> Callable:
    import torchvision
    net = torchvision.models.resnet50(weights="IMAGENET1K_V1")
    return torch.nn.Sequential(*list(net.children())[:-2])


@torch.no_grad()
def image_features(images: List[Optional[str]], root: str, device, net=None, batch: int = 64):
    net = (net or resnet50_regions()).to(device).eval()
    prep = transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    names = sorted({x for x in images if x is not None})
    regions, dct = {}, {}
    for i in range(0, len(names), batch):
        pics = [open_rgb(root, n) for n in names[i:i + batch]]
        fmap = net(torch.stack([prep(p) for p in pics]).to(device))
        fmap = fmap.flatten(2).transpose(1, 2).half().cpu().numpy()
        for n, p, f in zip(names[i:i + batch], pics, fmap):
            regions[n] = f
            dct[n] = dct_histogram(np.asarray(p.convert("L"), np.float32))
    shape = next(iter(regions.values())).shape if regions else (1, 1)
    reg = np.stack([regions[x] if x is not None else np.zeros(shape, np.float16) for x in images])
    hist = np.stack([dct[x] if x is not None else np.zeros((64, 32), np.float32) for x in images])
    return reg, reg.astype(np.float32).mean(1), hist


@torch.no_grad()
def clip_features(texts: List[str], images: List[Optional[str]], root: str, name: str, device, batch: int = 64):
    from transformers import AutoModel, AutoProcessor
    proc, model = AutoProcessor.from_pretrained(name), AutoModel.from_pretrained(name).to(device).eval()

    def tensor(out):
        if torch.is_tensor(out):
            return out
        return out.pooler_output if getattr(out, "pooler_output", None) is not None else out[0]

    txt = []
    for i in range(0, len(texts), batch):
        enc = proc(text=[t or "." for t in texts[i:i + batch]], padding=True, truncation=True, max_length=52,
                   return_tensors="pt").to(device)
        txt.append(tensor(model.get_text_features(**enc)).float().cpu().numpy())
    names = sorted({x for x in images if x is not None})
    emb = {}
    for i in range(0, len(names), batch):
        pix = proc(images=[open_rgb(root, n) for n in names[i:i + batch]], return_tensors="pt").to(device)
        out = tensor(model.get_image_features(pixel_values=pix["pixel_values"])).float().cpu().numpy()
        emb.update(zip(names[i:i + batch], out))
    dim = len(next(iter(emb.values()))) if emb else txt[0].shape[1]
    img = np.stack([emb[x] if x is not None else np.zeros(dim, np.float32) for x in images])
    return np.concatenate(txt), img


def extract(records: List[dict], root: str, text_encoder: str, device, cache_dir: Optional[str] = None,
            clip: Optional[str] = None, max_len: int = 192, text_model=None, tokenizer=None,
            image_net=None) -> Dict[str, np.ndarray]:
    key = cache_key(records, text_encoder, str(max_len))
    folder = os.path.join(cache_dir, f"features_{key}") if cache_dir else None
    wanted = ["tokens", "mask", "cls", "regions", "pooled", "dct", "has_image"] + (["clip_txt", "clip_img"] if clip else [])
    out = {}
    if folder and all(os.path.exists(os.path.join(folder, k + ".npy")) for k in wanted):
        return {k: np.load(os.path.join(folder, k + ".npy"), mmap_mode="r") for k in wanted}
    if folder and all(os.path.exists(os.path.join(folder, k + ".npy")) for k in wanted[:7]):
        out = {k: np.load(os.path.join(folder, k + ".npy"), mmap_mode="r") for k in wanted[:7]}
    texts, images = [r["text"] for r in records], [r.get("image") for r in records]
    if not out:
        out["tokens"], out["mask"], out["cls"] = text_features(texts, text_encoder, device, max_len,
                                                                model=text_model, tok=tokenizer)
        out["regions"], out["pooled"], out["dct"] = image_features(images, root, device, net=image_net)
        out["has_image"] = np.array([x is not None for x in images])
    if clip and "clip_txt" not in out:
        out["clip_txt"], out["clip_img"] = clip_features(texts, images, root, clip, device)
    if folder:
        os.makedirs(folder, exist_ok=True)
        for k, v in out.items():
            path = os.path.join(folder, k + ".npy")
            if not os.path.exists(path):
                np.save(path, np.asarray(v))
    return out
