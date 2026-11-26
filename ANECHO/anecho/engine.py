from __future__ import annotations

import dataclasses
import json
import os
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from coolantpp.data import holdout, read_manifest
from coolantpp.engine import pick_device
from coolantpp.metrics import classification_metrics

from .config import Config
from .features import extract
from .groups import echo_groups
from .kernels import FAMILIES, VIEWS, cosines
from .model import KernelEvidence


def resolve_views(spec: str):
    out = []
    for part in spec.split(","):
        out += FAMILIES.get(part.strip(), (part.strip(),))
    bad = [v for v in out if v not in VIEWS]
    if bad:
        raise ValueError(f"unknown views {bad}")
    return out


def left_out(cfg: Config, train):
    """Group label of every training post: what is left out together."""
    rng = np.random.default_rng(cfg.seed)
    if cfg.groups == "post":
        return np.arange(len(train))
    if cfg.groups == "event":
        return np.unique([r["event"] for r in train], return_inverse=True)[1]
    g = echo_groups([r["text"] for r in train], [r.get("image") for r in train], cfg.echo_threshold, cfg.echo_text,
                    cfg.echo_image)
    return rng.permutation(g) if cfg.groups == "random" else g


def capped(groups, cap: int, seed: int):
    if not cap:
        return None
    order = np.random.default_rng(seed).permutation(len(groups))
    seen, keep = {}, []
    for i in order:
        seen[groups[i]] = seen.get(groups[i], 0) + 1
        if seen[groups[i]] <= cap:
            keep.append(i)
    return np.sort(keep)


def metrics(logit, y):
    m = classification_metrics(y.astype(int), (logit > 0).astype(int))
    m["auroc"] = float(roc_auc_score(y, logit)) if len(set(y.tolist())) > 1 else float("nan")
    m["nll"] = float(np.mean(np.logaddexp(0, -logit * (2 * y - 1))))
    return m


def run(cfg: Config, log=print, **models):
    t0 = time.time()
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = pick_device()
    records = read_manifest(cfg.manifest)
    root = cfg.image_root or os.path.dirname(os.path.abspath(cfg.manifest))
    feats = extract(records, root, cfg.text_encoder, device, cfg.cache_dir, **models)
    fit = np.array([i for i, r in enumerate(records) if r["split"] == "train"])
    val = np.array([], int)
    if cfg.val_ratio > 0:
        held = {r["id"] for r in holdout([records[i] for i in fit], cfg.val_ratio, "event", seed=cfg.val_seed)[1]}
        val, fit = (np.array([i for i in fit if (records[i]["id"] in held) == b]) for b in (True, False))
    test = np.array([i for i, r in enumerate(records) if r["split"] == "test"])
    train, y = [records[i] for i in fit], np.array([records[i]["label"] for i in fit], float)
    groups, views = left_out(cfg, train), resolve_views(cfg.views)
    cos = cosines(feats, [r["text"] for r in records], fit, [test] + ([val] if len(val) else []), views, device)
    pairs = [("raw3", v) for v in views if v.startswith("stage")] if cfg.cross and "raw3" in views else []
    model = KernelEvidence(views, pairs, cfg.steps, cfg.lr, cfg.learn)
    # The cap is per image, whatever is left out, so that a few viral images do not dominate what is learned.
    viral = [r.get("image") or f"post {i}" for i, r in enumerate(train)]
    model.fit(cos, y, groups, capped(viral, cfg.cap, cfg.seed))
    logit = model.predict(cos, 1)
    result = {"test": metrics(logit, np.array([records[i]["label"] for i in test], float)),
              "objective": model.history[-1], "weights": model.weights(), "left_out_groups": int(len(set(groups.tolist()))),
              "seconds": time.time() - t0, "config": dataclasses.asdict(cfg)}
    log(f"train={len(fit)} ({result['left_out_groups']} groups left out in turn) test={len(test)} views={len(views)} "
        f"objective={result['objective']:.4f} {result['seconds']:.0f}s")
    log("test: " + json.dumps({k: round(v, 4) for k, v in result["test"].items()}))
    os.makedirs(cfg.output_dir, exist_ok=True)
    extra = {}
    if len(val):
        extra = {"val_ids": np.array([records[i]["id"] for i in val]), "val_logit": model.predict(cos, 2),
                 "val_label": np.array([records[i]["label"] for i in val])}
    np.savez_compressed(os.path.join(cfg.output_dir, "test_predictions.npz"), **extra,
                        ids=np.array([records[i]["id"] for i in test]), logit=logit,
                        label=np.array([records[i]["label"] for i in test]))
    torch.save({**model.state(), "train_ids": [records[i]["id"] for i in fit], "config": dataclasses.asdict(cfg)},
               os.path.join(cfg.output_dir, "model.pt"))
    with open(os.path.join(cfg.output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result
