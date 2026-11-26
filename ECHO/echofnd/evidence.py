"""Out-of-echo evidence: what OTHER stories say about a post.

A post retrieved against its own training set finds its own near-copies, which carry its label; a new story has none.
Every statistic below is therefore computed for a training post without any member of its echo group
(neighbours: exclusion; linear model: cross-fitting over echo groups), so that it means the same thing at training
and at test time. Nothing here looks at validation or test labels.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

NAMES = ("vote", "top", "linear")


def _logit(p, eps=0.02):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def _vectorise(ngrams, fit: List[str], query: List[str]):
    v = TfidfVectorizer(analyzer="char", ngram_range=ngrams, min_df=min(2, len(fit)), sublinear_tf=True)
    return v.fit_transform(fit), v.transform(query)


def neighbour_vote(sim: np.ndarray, groups: np.ndarray, label: np.ndarray, k: int, own=None) -> Tuple:
    """One vote per echo group (its best member, weighted by similarity). ``own``: group to exclude, per query."""
    u, inv = np.unique(groups, return_inverse=True)
    best = np.zeros((len(sim), len(u)))
    order = np.argsort(inv, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(inv[order])) + 1]
    best = np.maximum.reduceat(sim[:, order], starts, axis=1)
    share = np.bincount(inv, label) / np.bincount(inv)
    if own is not None:
        best[np.arange(len(sim)), np.searchsorted(u, own)] = -1.0
    k = min(k, len(u) - 1)
    top = np.argpartition(-best, k - 1, axis=1)[:, :k]
    w = np.take_along_axis(best, top, 1).clip(0) + 1e-6
    return (w * share[top]).sum(1) / w.sum(1), best.max(1).clip(0)


def lexical(train_text, train_label, groups, query_text=None, k=20, folds=5, c=10.0, exclude=True, seed=0):
    """(n, 3) evidence of ``query_text`` under the training posts; of the training posts themselves when it is None.

    ``exclude=False`` is the naive version (a training post may see its own echoes): the ablation.
    """
    y, g = np.asarray(train_label, dtype=float), np.asarray(groups)
    if query_text is not None:
        a, b = _vectorise((1, 2), train_text, query_text)
        vote, top = neighbour_vote((b @ a.T).toarray(), g, y, k)
        a, b = _vectorise((1, 3), train_text, query_text)
        linear = LogisticRegression(C=c, max_iter=400).fit(a, y).decision_function(b)
        return np.column_stack([_logit(vote), top, linear])
    a, _ = _vectorise((1, 2), train_text, train_text[:1])
    sim = (a @ a.T).toarray()
    np.fill_diagonal(sim, 0.0)
    if exclude:
        vote, top = neighbour_vote(sim, g, y, k, own=g)
    else:  # every other post votes for itself
        vote, top = neighbour_vote(sim, np.arange(len(y)), y, k, own=np.arange(len(y)))
    linear = np.zeros(len(y))
    u = np.unique(g) if exclude else np.arange(len(y))
    part = np.random.default_rng(seed).permutation(len(u)) % folds
    fold = part[np.searchsorted(u, g)] if exclude else part
    for f in range(folds):
        fit, out = np.flatnonzero(fold != f), np.flatnonzero(fold == f)
        a, b = _vectorise((1, 3), [train_text[i] for i in fit], [train_text[i] for i in out])
        linear[out] = LogisticRegression(C=c, max_iter=400).fit(a, y[fit]).decision_function(b)
    return np.column_stack([_logit(vote), top, linear])


class Calibrator:
    """Evidence -> one calibrated log-odds, fitted on out-of-echo training evidence (one vote per echo group)."""

    def fit(self, z, label, groups):
        _, inv, size = np.unique(groups, return_inverse=True, return_counts=True)
        self.mu, self.sd = z.mean(0), z.std(0) + 1e-9
        self.lr = LogisticRegression(C=1.0).fit((z - self.mu) / self.sd, label, sample_weight=1.0 / size[inv] ** 0.5)
        return self

    def __call__(self, z):
        return self.lr.decision_function((z - self.mu) / self.sd)
