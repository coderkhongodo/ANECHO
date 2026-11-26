"""Shared protocol for every baseline: the same echo-disjoint validation as COOLANT++ / ANECHO (10% of the training
echo groups, hold-out seed 0), at most 50 epochs, patience 10 on validation accuracy, test scored once."""
from __future__ import annotations

import copy
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score

from coolantpp.data import holdout, read_manifest
from coolantpp.engine import pick_device
from coolantpp.metrics import classification_metrics

from .features import extract
from .models import LR, NEEDS, build


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def to_device(feats, keys, device):
    out = {}
    for k in keys:
        t = torch.from_numpy(np.ascontiguousarray(feats[k]))
        out[k] = t.to(device)
    return out


def batch(feats, idx):
    return {k: v[idx].float() if v.dtype == torch.float16 else v[idx] for k, v in feats.items()}


@torch.no_grad()
def scores(model, feats, idx, size=256):
    """Fake-minus-real logits. CAFE samples its latent distributions even at inference (as the original code does);
    the sampling seed is fixed here, in a forked RNG, so that a reloaded checkpoint predicts exactly the same and
    training's random stream is untouched. Models that do not sample are unaffected."""
    model.eval()
    with torch.random.fork_rng(devices=[idx.device] if idx.is_cuda else []):
        torch.manual_seed(0)
        out = [model(batch(feats, idx[i:i + size]))[0] for i in range(0, len(idx), size)]
    logits = torch.cat(out) if out else torch.zeros(0, 2, device=idx.device)
    return (logits[:, 1] - logits[:, 0]).float()


def fit_predict(name, feats, y, train, val, test, epochs=50, patience=10, batch_size=64, seed=1, events=None,
                log=print):
    """Train on ``train``, select the epoch on ``val``; ``y`` of ``test`` is never read here."""
    seed_everything(seed)
    model = build(name, feats, int(events.max()) + 1 if events is not None else 2).to(y.device)
    opt = torch.optim.Adam(model.parameters(), lr=LR[name])
    gen = torch.Generator().manual_seed(seed)
    total, step = epochs * math.ceil(len(train) / batch_size), 0
    best, best_state, best_epoch, bad = -1.0, None, 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = train[torch.randperm(len(train), generator=gen).to(train.device)]
        loss_sum = 0.0
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            if len(idx) < 2:  # BatchNorm needs two posts
                continue
            logits, aux = model(batch(feats, idx), y=y[idx], progress=step / total,
                                event=None if events is None else events[idx])
            loss = F.cross_entropy(logits, y[idx]) + aux
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            loss_sum += loss.item() * len(idx)
        acc = ((scores(model, feats, val) > 0).long() == y[val]).float().mean().item()
        log(f"epoch {epoch:02d} loss={loss_sum / len(train):.4f} val_acc={acc:.4f}")
        if acc > best:
            best, best_epoch, bad = acc, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                log(f"early stop, best epoch {best_epoch}")
                break
    model.load_state_dict(best_state)
    info = {"val_accuracy": best, "best_epoch": best_epoch, "epochs_run": epoch, "model": model}
    return scores(model, feats, val), scores(model, feats, test), info


def metrics(logit, y):
    m = classification_metrics(y.astype(int), (logit > 0).astype(int))
    m["auroc"] = float(roc_auc_score(y, logit)) if len(set(y.tolist())) > 1 else float("nan")
    return m


def run(cfg, log=print, **models):
    t0 = time.time()
    device = pick_device()
    records = read_manifest(cfg.manifest)
    root = os.path.dirname(os.path.abspath(cfg.manifest))
    clip = cfg.clip if cfg.model == "fndclip" else None
    if cfg.model == "fndclip" and not clip:
        raise ValueError("fndclip needs --clip")
    feats = extract(records, root, cfg.text_encoder, device, cfg.cache_dir, clip=clip, **models)
    index = {r["id"]: i for i, r in enumerate(records)}
    train = [r for r in records if r["split"] == "train"]
    test = [r for r in records if r["split"] == "test"]
    train, val = holdout(train, cfg.val_ratio, "event", seed=0)  # the hold-out COOLANT++ and ANECHO use
    ids = [torch.tensor([index[r["id"]] for r in part], device=device) for part in (train, val, test)]
    y = torch.tensor([r["label"] for r in records], device=device)
    events = None
    if cfg.model == "eann":  # EANN's events: clusters of the training texts (label-free), as in the paper
        cls = np.asarray(feats["cls"])[ids[0].cpu().numpy()]
        cls = cls / np.linalg.norm(cls, axis=1, keepdims=True).clip(1e-8)
        k = max(2, min(cfg.events, len(cls) // 20))
        events = torch.zeros(len(records), dtype=torch.long, device=device)
        events[ids[0]] = torch.tensor(KMeans(k, n_init=4, random_state=0).fit_predict(cls), dtype=torch.long,
                                      device=device)
    on_device = to_device(feats, NEEDS[cfg.model], device)
    log(f"{cfg.model}: train={len(train)} val={len(val)} test={len(test)} on {device}")
    val_logit, test_logit, info = fit_predict(cfg.model, on_device, y, *ids, epochs=cfg.epochs, patience=cfg.patience,
                                              batch_size=cfg.batch_size, seed=cfg.seed, events=events, log=log)
    test_logit, val_logit = test_logit.cpu().numpy(), val_logit.cpu().numpy()
    model = info.pop("model")
    y_test = np.array([r["label"] for r in test])
    result = {"test": metrics(test_logit, y_test), **info, "seconds": time.time() - t0, "config": vars(cfg)}
    log("test: " + json.dumps({k: round(v, 4) for k, v in result["test"].items()}))
    os.makedirs(cfg.output_dir, exist_ok=True)
    np.savez_compressed(os.path.join(cfg.output_dir, "test_predictions.npz"),
                        ids=np.array([r["id"] for r in test]), logit=test_logit, label=y_test,
                        val_ids=np.array([r["id"] for r in val]), val_logit=val_logit,
                        val_label=np.array([r["label"] for r in val]))
    torch.save({"model": cfg.model, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "config": vars(cfg)}, os.path.join(cfg.output_dir, "model.pt"))
    with open(os.path.join(cfg.output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result
