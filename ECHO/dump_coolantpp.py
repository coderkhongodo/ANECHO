"""Control: validation and held-out logits of trained COOLANT++ checkpoints, so that the same evidence can be added.

python dump_coolantpp.py ../COOLANT++/outputs/echodev_coolantpp/fold0_seed1 [...]
"""
import os
import sys

import numpy as np
import torch
from transformers import AutoTokenizer

import echofnd  # noqa: F401
from coolantpp.config import build_config
from coolantpp.engine import make_loader, pick_device, predict, split_records
from coolantpp.model import build_model

for path in sys.argv[1:]:
    ckpt = torch.load(os.path.join(path, "best.pt"), map_location="cpu", weights_only=True)
    cfg = build_config(ckpt["config"])
    cfg.pretrained = False
    device = pick_device()
    model = build_model(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device)
    _, val, test = split_records(cfg)
    tok = AutoTokenizer.from_pretrained(cfg.text_encoder)
    out = {}
    for prefix, records in (("val_", val), ("", test)):
        p = predict(model, make_loader(records, cfg, tok, shuffle=False), device)
        print(path, prefix, {k: tuple(getattr(v, "shape", ())) for k, v in p.items()}, flush=True)
        out[prefix + "ids"] = np.array(p["ids"])
        out[prefix + "label"], out[prefix + "logit"] = np.asarray(p["label"]), np.asarray(p["logits"])
    np.savez_compressed(os.path.join(path, "test_predictions.npz"), **out)
