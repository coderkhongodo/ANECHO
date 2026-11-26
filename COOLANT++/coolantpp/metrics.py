"""Classification, alignment (Supplementary Table S5) and gate (Table S12) metrics."""
from __future__ import annotations

from typing import Dict, Optional

import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from .losses import symmetric_kl


def classification_metrics(y_true, y_pred) -> Dict[str, float]:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f.mean()),
        "fake_precision": float(p[1]), "fake_recall": float(r[1]), "fake_f1": float(f[1]),
        "real_precision": float(p[0]), "real_recall": float(r[0]), "real_f1": float(f[0]),
    }


def retrieval_at_1(a: torch.Tensor, b: torch.Tensor, tol: float = 1e-6,
                   chunk: int = 1024) -> float:
    """Share of rows of ``a`` whose paired row of ``b`` ranks first by cosine similarity.

    Ties share the credit (1 / number of tied items), so a collapsed bank that maps every
    post to the same distribution scores 1/N instead of a misleading 1.0.
    """
    a = torch.nn.functional.normalize(a, dim=-1)
    b = torch.nn.functional.normalize(b, dim=-1)
    credit = 0.0
    for start in range(0, len(a), chunk):
        sim = a[start:start + chunk] @ b.t()
        idx = torch.arange(start, start + len(sim), device=sim.device)
        own = sim.gather(1, idx.unsqueeze(1))
        beaten = (sim > own + tol).any(dim=1)
        ties = ((sim - own).abs() <= tol).sum(dim=1).clamp_min(1)
        credit += float(((~beaten).double() / ties).sum())
    return credit / len(a)


def alignment_metrics(log_alpha_v: torch.Tensor, log_alpha_t: torch.Tensor) -> Dict[str, float]:
    av, at = log_alpha_v.exp(), log_alpha_t.exp()
    top_v, top_t = av.argmax(-1), at.argmax(-1)

    def perplexity(alpha):  # effective number of prototypes used; 1 = collapsed
        mean = alpha.mean(0)
        return float(torch.exp(-(mean * mean.clamp_min(1e-12).log()).sum()))

    return {
        "alignment_kl": float(symmetric_kl(log_alpha_v, log_alpha_t).mean()),
        "top1_agreement": float((top_v == top_t).float().mean()),
        "r_at_1": (retrieval_at_1(av, at) + retrieval_at_1(at, av)) / 2,
        "prototype_perplexity_v": perplexity(av),
        "prototype_perplexity_t": perplexity(at),
    }


def gate_metrics(gate: Optional[torch.Tensor]) -> Dict[str, float]:
    if gate is None:
        return {}
    mean = gate.mean(0)
    return {"gate_v": float(mean[0]), "gate_t": float(mean[1]), "gate_f": float(mean[2])}
