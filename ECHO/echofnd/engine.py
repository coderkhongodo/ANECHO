from __future__ import annotations

import copy
import dataclasses
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

from coolantpp.config import build_config as cpp_config
from coolantpp.encoders import TextEncoder, VisualEncoder
from coolantpp.engine import pick_device, seed_everything, split_records
from coolantpp.metrics import classification_metrics

from .config import Config
from .data import Posts
from .evidence import NAMES, Calibrator, lexical
from .groups import echo_groups, echo_weights, effective_size


class Net(nn.Module):
    """Encoders and projections of COOLANT++, unit-norm embeddings, one linear head per text view. Returns (B, V)."""

    def __init__(self, cfg, visual, text):
        super().__init__()
        self.amp, self.visual, self.text, self.use = cfg.amp, visual, text, cfg.modality
        self.drop = nn.Dropout(cfg.dropout)
        self.proj_v, self.proj_t = nn.Linear(visual.out_dim, cfg.dim), nn.Linear(text.out_dim, cfg.dim)
        self.joint = nn.ModuleList(nn.Linear((2 if self.use == "both" else 1) * cfg.dim, 1)
                                   for _ in range(2 if cfg.text_form == "dual" else 1))
        if cfg.evidence == "joint":
            self.ev = nn.Linear(len(NAMES), 1)
            nn.init.zeros_(self.ev.weight)

    def forward(self, image, input_ids, attention_mask, z=None):
        with torch.autocast(device_type=image.device.type, dtype=torch.bfloat16, enabled=self.amp):
            f_v = self.visual(image)
            f_t = [self.text(i, m) for i, m in zip(input_ids, attention_mask)]
        e_v = F.normalize(self.proj_v(self.drop(f_v.float())), dim=-1)
        out = []
        for f, head in zip(f_t, self.joint):
            e_t = F.normalize(self.proj_t(self.drop(f.float())), dim=-1)
            parts = {"both": [e_v, e_t], "text": [e_t], "image": [e_v]}[self.use]
            out.append(head(self.drop(torch.cat(parts, -1))))
        out = torch.cat(out, -1)
        return out if z is None else out + self.ev(z)


def default_net(cfg):
    return Net(cfg, VisualEncoder(cfg.visual_encoder, cfg.pretrained),
               TextEncoder(cfg.text_encoder, cfg.pretrained, cfg.text_pooling))


class Mates:
    """A random other member of each post's echo group (the post itself when it is alone)."""

    def __init__(self, groups: np.ndarray):
        self.members = {}
        for i, g in enumerate(groups.tolist()):
            self.members.setdefault(g, []).append(i)
        self.groups = groups

    def draw(self, idx: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
        out = []
        for i in idx.tolist():
            m = self.members[int(self.groups[i])]
            if len(m) == 1:
                out.append(i)
                continue
            j = m[int(torch.randint(len(m) - 1, (1,), generator=rng))]
            out.append(m[-1] if j == i else j)
        return torch.tensor(out)


@torch.no_grad()
def predict(net, posts, cfg, device):
    net.eval()
    out = torch.cat([net(**posts.batch(i, device)) for i in torch.arange(len(posts)).split(2 * cfg.batch_size)])
    return out if posts.offset is None else out + posts.offset.to(device)[:, None]


def metrics(logit, y):
    t = y.cpu().numpy().astype(int)
    m = classification_metrics(t, (logit > 0).cpu().numpy().astype(int))
    m["auroc"] = float(roc_auc_score(t, logit.cpu().numpy()))
    return m


def train(cfg, net, posts, weight, mates, val, device, log, trace=None):
    net.to(device)
    avg = copy.deepcopy(net).requires_grad_(False) if cfg.ema > 0 else None
    backbone = list(net.visual.parameters()) + list(net.text.parameters())
    ids = {id(p) for p in backbone}
    opt = torch.optim.Adam([{"params": [p for p in net.parameters() if id(p) not in ids], "lr": cfg.lr},
                            {"params": backbone, "lr": cfg.backbone_lr}])
    y, w, y_val = posts.label.to(device), weight.to(device), val.label.to(device)
    rng = torch.Generator().manual_seed(cfg.seed)
    best, best_epoch, state, step, history = -1.0, 0, None, 0, []
    for epoch in range(1, cfg.epochs + 1):
        t0, total = time.time(), 0.0
        net.train()
        for idx in torch.randperm(len(posts)).split(cfg.batch_size):
            if len(idx) < 2:
                continue
            j = idx.to(device)
            logit = net(**posts.batch(idx, device))
            if posts.offset is not None:
                logit = logit + posts.offset[idx].to(device)[:, None]
            target = y[j][:, None].expand_as(logit)
            loss = (w[j][:, None] * F.binary_cross_entropy_with_logits(logit, target, reduction="none")).mean()
            if cfg.consistency > 0:
                pair = mates.draw(idx, rng) if cfg.mate == "echo" else idx
                other = net(**posts.batch(pair, device))
                if posts.offset is not None:
                    other = other + posts.offset[pair].to(device)[:, None]
                p, q = torch.sigmoid(logit), torch.sigmoid(other)
                loss = loss + cfg.consistency * (w[j][:, None] * (p - q).pow(2)).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            total += float(loss) * len(idx) / len(posts)
            if avg is not None:
                d = min(cfg.ema, (1 + step) / (10 + step))
                with torch.no_grad():
                    for a, b in zip(avg.parameters(), net.parameters()):
                        a.lerp_(b, 1 - d)
                    for a, b in zip(avg.buffers(), net.buffers()):
                        a.copy_(b)
        model = avg if avg is not None else net
        m = metrics(predict(model, val, cfg, device).mean(1), y_val)
        history.append({"epoch": epoch, "loss": total, "val": m})
        if trace is not None:
            history[-1]["held_out"] = predict(model, trace, cfg, device).cpu().tolist()
        log(f"epoch {epoch:02d} loss={total:.4f} | val_acc={m['accuracy']:.4f} auroc={m['auroc']:.4f} "
            f"| {time.time() - t0:.1f}s")
        if m["accuracy"] > best:
            best, best_epoch = m["accuracy"], epoch
            state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if cfg.patience and epoch - best_epoch >= cfg.patience:
            break
    model = avg if avg is not None else net
    model.load_state_dict(state)
    return model, {"best_epoch": best_epoch, "val_acc": best, "history": history}


def attach_evidence(cfg, posts, val, final, groups, log):
    """Out-of-echo evidence for the three splits; validation and test labels are never used here."""
    y, text = posts.label.numpy(), [r["text"] for r in posts.records]
    z = lexical(text, y, groups, k=cfg.neighbours, exclude=cfg.exclude)
    cal = Calibrator().fit(z, y, groups)
    log("evidence: " + " ".join(f"{n}={c:.2f}" for n, c in zip(NAMES, cal.lr.coef_[0])))
    for p, q in ((posts, z), *((p, lexical(text, y, groups, [r["text"] for r in p.records], k=cfg.neighbours))
                               for p in (val, final))):
        p.score = torch.tensor(cal(q), dtype=torch.float32)
        if cfg.evidence == "offset":
            p.offset = p.score
        if cfg.evidence == "joint":
            p.z = torch.tensor((q - cal.mu) / cal.sd, dtype=torch.float32)


def stack(x, y):
    """One weight per stream (text views, calibrated evidence) and a bias, fitted on echo-disjoint validation."""
    return LogisticRegression(C=1.0).fit(x, y)


def run(cfg: Config, log=print, make_net=default_net):
    seed_everything(cfg.seed)
    device = pick_device()
    tr, va, te = split_records(cpp_config({k: getattr(cfg, k) for k in
                                           ("manifest", "selection", "val_ratio", "val_by")}))
    root = cfg.image_root or os.path.dirname(os.path.abspath(cfg.manifest))
    tok = AutoTokenizer.from_pretrained(cfg.text_encoder)
    posts, val = Posts(tr, tok, cfg, root), Posts(va, tok, cfg, root)
    name, final = ("val", val) if cfg.dev else ("test", Posts(te, tok, cfg, root))
    groups = echo_groups([r["text"] for r in tr], [r["image"] for r in tr], cfg.echo_threshold,
                         cfg.echo_text, cfg.echo_image)
    weight = torch.tensor(echo_weights(groups, posts.label.numpy(), cfg.beta), dtype=torch.float32)
    log(f"train={len(tr)} in {effective_size(groups)} echo groups, val={len(va)} "
        f"test={'not loaded' if cfg.dev else len(te)} on {device}; weight range "
        f"{float(weight.min()):.3f}-{float(weight.max()):.3f}")
    if cfg.evidence != "none":
        attach_evidence(cfg, posts, val, final, groups, log)
    net, fit = train(cfg, make_net(cfg), posts, weight, Mates(groups), val, device, log, final if cfg.trace else None)
    logit, logit_val = predict(net, final, cfg, device), predict(net, val, cfg, device)
    result = {name: metrics(logit.mean(1), final.label), "best_epoch": fit["best_epoch"], "val_acc": fit["val_acc"],
              "groups": effective_size(groups), "config": dataclasses.asdict(cfg), "history": fit["history"]}
    extra = {"val_logit": logit_val.cpu().numpy(), "val_label": val.label.numpy(),
             "val_ids": np.array([r["id"] for r in val.records])}
    x_val, x = extra["val_logit"], logit.cpu().numpy()
    if cfg.evidence != "none":
        extra.update(score=final.score.numpy(), val_score=val.score.numpy())
        if cfg.evidence == "offset":
            x_val, x = x_val - extra["val_score"][:, None], x - extra["score"][:, None]
        x_val, x = np.column_stack([x_val, extra["val_score"]]), np.column_stack([x, extra["score"]])
        result["evidence_only"] = metrics(final.score, final.label)
    if x.shape[1] > 1:
        lr = stack(x_val, extra["val_label"])
        result["stack"] = {**metrics(torch.tensor(lr.decision_function(x)), final.label), "weights": lr.coef_[0].tolist()}
        log("stack: " + json.dumps({k: round(v, 4) for k, v in result["stack"].items() if k != "weights"})
            + " weights " + " ".join(f"{w:.2f}" for w in lr.coef_[0]))
    log(f"{name}: " + json.dumps({k: round(v, 4) for k, v in result[name].items()}))
    os.makedirs(cfg.output_dir, exist_ok=True)
    np.savez_compressed(os.path.join(cfg.output_dir, f"{name}_predictions.npz"),
                        ids=np.array([r["id"] for r in final.records]), label=final.label.numpy(),
                        logit=logit.cpu().numpy(), **extra)
    with open(os.path.join(cfg.output_dir, "dev.json" if cfg.dev else "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result
