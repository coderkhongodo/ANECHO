"""Training and evaluation loops."""
from __future__ import annotations

import dataclasses
import json
import os
import random
import time
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .config import Config
from .data import Collator, NewsDataset, holdout, read_manifest
from .losses import compute_losses
from .metrics import alignment_metrics, classification_metrics, gate_metrics
from .model import COOLANTPlusPlus, build_model


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_device(batch: dict, device: torch.device) -> dict:
    inputs = {k: v.to(device, non_blocking=True) for k, v in batch["inputs"].items()}
    return {**batch, "inputs": inputs, "label": batch["label"].to(device, non_blocking=True)}


def make_loader(records, cfg: Config, tokenizer, shuffle: bool,
                image_root: Optional[str] = None) -> DataLoader:
    root = image_root or cfg.image_root or os.path.dirname(os.path.abspath(cfg.manifest))
    generator = torch.Generator().manual_seed(cfg.seed)
    return DataLoader(NewsDataset(records, root, cfg.image_size), batch_size=cfg.batch_size,
                      shuffle=shuffle, num_workers=cfg.num_workers, generator=generator,
                      pin_memory=torch.cuda.is_available(),
                      collate_fn=Collator(tokenizer, cfg.max_tokens))


def make_optimizer(model: COOLANTPlusPlus, cfg: Config) -> torch.optim.Adam:
    backbone = [p for p in model.backbone_parameters() if p.requires_grad]
    backbone_ids = {id(p) for p in backbone}
    heads = [p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids]
    groups = [{"params": heads, "lr": cfg.lr}]
    if backbone:
        groups.append({"params": backbone,
                       "lr": cfg.lr if cfg.backbone_lr is None else cfg.backbone_lr})
    return torch.optim.Adam(groups, lr=cfg.lr)


def train_one_epoch(model, loader, optimizer, cfg: Config, device,
                    alignment_only: bool = False) -> Dict[str, float]:
    model.train()
    sums: Dict[str, float] = {}
    count = 0
    for batch in loader:
        batch = to_device(batch, device)
        out = model(**batch["inputs"])
        loss, terms = compute_losses(out, batch["label"], cfg, alignment_only)
        if not torch.isfinite(loss):
            raise FloatingPointError(
                f"non-finite loss: { {k: float(v) for k, v in terms.items()} }")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], cfg.grad_clip)
        optimizer.step()
        n = len(batch["label"])
        count += n
        for k, v in terms.items():
            sums[k] = sums.get(k, 0.0) + float(v) * n
    return {k: v / count for k, v in sums.items()}


@torch.no_grad()
def predict(model, loader, device) -> dict:
    """Runs the whole loader; tensors are returned on the CPU."""
    model.eval()
    store: Dict[str, list] = {}
    ids = []
    for batch in loader:
        batch = to_device(batch, device)
        out = model(**batch["inputs"])
        ids.extend(batch["ids"])
        row = {"label": batch["label"], "logits": out.logits, "r": out.r,
               "log_alpha_v": out.log_alpha_v, "log_alpha_t": out.log_alpha_t,
               "log_gate": out.log_gate}
        for k, v in row.items():
            if v is not None:
                store.setdefault(k, []).append(v.cpu())
    result = {k: torch.cat(v) for k, v in store.items()}
    result["ids"] = ids
    return result


def summarize(pred: dict) -> Dict[str, float]:
    metrics = classification_metrics(pred["label"].numpy(), pred["logits"].argmax(-1).numpy())
    if "log_alpha_v" in pred:
        metrics.update(alignment_metrics(pred["log_alpha_v"], pred["log_alpha_t"]))
    if "log_gate" in pred:
        metrics.update(gate_metrics(pred["log_gate"].exp()))
    return metrics


def fit(model: COOLANTPlusPlus, train_loader, eval_loader, cfg: Config, device,
        log=print) -> Dict[str, object]:
    """Trains in place and leaves the selected epoch's weights loaded in ``model``."""
    model.to(device)
    history = []

    if cfg.mode != "joint":
        # Stage 1: encoders + bank on L_CA only (no labels). Stage 2 below continues from
        # these weights with the bank frozen or fine-tuned.
        optimizer = make_optimizer(model, cfg)
        for epoch in range(1, cfg.stage1_epochs + 1):
            terms = train_one_epoch(model, train_loader, optimizer, cfg, device,
                                    alignment_only=True)
            history.append({"stage": 1, "epoch": epoch, "train": terms})
            log(f"[stage 1] epoch {epoch} cc={terms['cc']:.4f} rf={terms['rf']:.4f}")
        if cfg.mode == "staged_frozen":
            model.bank.requires_grad_(False)

    optimizer = make_optimizer(model, cfg)
    best_acc, best_epoch, best_state, warned = -1.0, 0, None, False
    for epoch in range(1, cfg.epochs + 1):
        start = time.time()
        terms = train_one_epoch(model, train_loader, optimizer, cfg, device)
        entry = {"stage": 2, "epoch": epoch, "train": terms}
        line = (f"epoch {epoch:02d} loss={terms['total']:.4f} cls={terms['cls']:.4f} "
                f"cc={terms['cc']:.4f} rf={terms['rf']:.4f} reg={terms['reg']:.4f}")
        if eval_loader is not None:
            metrics = summarize(predict(model, eval_loader, device))
            entry["eval"] = metrics
            line += f" | {cfg.selection}_acc={metrics['accuracy']:.4f}"
            if "prototype_perplexity_v" in metrics:
                line += (f" proto_v/t={metrics['prototype_perplexity_v']:.1f}/"
                         f"{metrics['prototype_perplexity_t']:.1f}")
            if not warned and max(metrics.get("prototype_perplexity_v", 99.0),
                                  metrics.get("prototype_perplexity_t", 99.0)) < 2:
                log("WARNING: the concept bank has collapsed (both modalities use fewer than "
                    "2 prototypes); try normalize=unit or a smaller lr / lambda_ca")
                warned = True
            if metrics["accuracy"] > best_acc:
                best_acc, best_epoch = metrics["accuracy"], epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(entry)
        log(f"{line} | {time.time() - start:.1f}s")
        if eval_loader is not None and cfg.patience and epoch - best_epoch >= cfg.patience:
            log(f"early stop: no improvement for {cfg.patience} epochs")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = cfg.epochs
    return {"best_epoch": best_epoch, "history": history}


def split_records(cfg: Config):
    records = read_manifest(cfg.manifest)
    train = [r for r in records if r["split"] == "train"]
    test = [r for r in records if r["split"] == "test"]
    val = None
    if cfg.selection == "val":
        # The seed is fixed so that every seed / ablation sees the same validation posts.
        train, val = holdout(train, cfg.val_ratio, cfg.val_by, seed=0)
    return train, val, test


def run(cfg: Config, log=print) -> Dict[str, object]:
    """Full experiment: train, select, test once, write metrics.json and best.pt."""
    seed_everything(cfg.seed)
    device = pick_device()
    train, val, test = split_records(cfg)
    log(f"{cfg.manifest}: train={len(train)} val={len(val or [])} test={len(test)} on {device}")
    if cfg.selection == "test":
        log("WARNING: selecting the epoch on the test set; the reported score is optimistic")

    tokenizer = AutoTokenizer.from_pretrained(cfg.text_encoder)
    train_loader = make_loader(train, cfg, tokenizer, shuffle=True)
    test_loader = make_loader(test, cfg, tokenizer, shuffle=False)
    eval_loader = {"val": lambda: make_loader(val, cfg, tokenizer, shuffle=False),
                   "test": lambda: test_loader, "last": lambda: None}[cfg.selection]()

    model = build_model(cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log(f"parameters: {total / 1e6:.1f}M total, {trainable / 1e6:.1f}M trainable")

    info = fit(model, train_loader, eval_loader, cfg, device, log)
    metrics = summarize(predict(model, test_loader, device))
    log("test: " + json.dumps({k: round(v, 4) for k, v in metrics.items()}))

    os.makedirs(cfg.output_dir, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": dataclasses.asdict(cfg)},
               os.path.join(cfg.output_dir, "best.pt"))
    result = {"test": metrics, "best_epoch": info["best_epoch"],
              "params_m": total / 1e6, "config": dataclasses.asdict(cfg),
              "history": info["history"]}
    # Written last: run_experiments.py treats metrics.json as "this run is finished".
    with open(os.path.join(cfg.output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result
