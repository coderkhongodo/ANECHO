"""Tiny offline stand-ins: no checkpoint is ever downloaded by the tests."""
import json
import os
import random

import torch
import torch.nn as nn
from PIL import Image
from transformers import BertConfig, BertTokenizerFast

from coolantpp.config import build_config
from coolantpp.encoders import TextEncoder
from coolantpp.model import COOLANTPlusPlus

WORDS = ["alpha", "beta", "gamma", "delta", "hoax", "truth", "storm", "city"]
VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS


def tiny_bert_config():
    return BertConfig(vocab_size=len(VOCAB), hidden_size=32, num_hidden_layers=2,
                      num_attention_heads=2, intermediate_size=64, max_position_embeddings=64,
                      hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)


def tiny_bert_dir(path):
    os.makedirs(path, exist_ok=True)
    vocab = os.path.join(path, "vocab.txt")
    with open(vocab, "w") as f:
        f.write("\n".join(VOCAB))
    BertTokenizerFast(vocab_file=vocab, model_max_length=64).save_pretrained(path)
    tiny_bert_config().save_pretrained(path)
    return path


class TinyVisual(nn.Module):
    out_dim = 16

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x):
        return self.net(x)


def tiny_cfg(**kw):
    base = dict(dim=24, num_concepts=8, mlp_hidden=16, descriptor_dim=12, pretrained=False,
                num_workers=0, image_size=32, batch_size=16)
    return build_config({**base, **kw})


def tiny_model(**kw):
    cfg = tiny_cfg(**kw)
    return cfg, COOLANTPlusPlus(cfg, TinyVisual(),
                                TextEncoder(pretrained=False, hf_config=tiny_bert_config()))


def tiny_inputs(n=6, length=7, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(5, len(VOCAB), (n, length), generator=g)
    ids[:, 0] = 2
    return dict(image=torch.randn(n, 3, 32, 32, generator=g), input_ids=ids,
                attention_mask=torch.ones_like(ids))


def write_toy_dataset(root, n_train=96, n_test=32, seed=0):
    """label = 1 iff the text contains 'hoax'; images carry the same signal as a colour."""
    rng = random.Random(seed)
    os.makedirs(os.path.join(root, "img"), exist_ok=True)
    path = os.path.join(root, "manifest.jsonl")
    with open(path, "w") as f:
        for i in range(n_train + n_test):
            label = i % 2
            words = rng.sample(["alpha", "beta", "gamma", "delta", "storm", "city"], 3)
            words.insert(rng.randrange(4), "hoax" if label else "truth")
            image = None
            if i % 10:  # every tenth post has no image
                image = f"img/{i}.png"
                colour = (200, 40, 40) if label else (40, 40, 200)
                Image.new("RGB", (40, 30), colour).save(os.path.join(root, image))
            f.write(json.dumps({"id": str(i), "text": " ".join(words), "label": label,
                                "split": "train" if i < n_train else "test", "image": image,
                                "event": f"e{i // 8}", "timestamp": 1000.0 + i}) + "\n")
    return path
