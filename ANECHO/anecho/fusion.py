from __future__ import annotations

import os
from typing import List, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression

from .engine import metrics


def load(path: str):
    """(ids, label, logit, val_ids, val_label, val_logit); two-class logits become log-odds of class 1 (fake)."""
    z = np.load(os.path.join(path, "test_predictions.npz"), allow_pickle=True)

    def odds(x):
        x = np.asarray(x, float)
        return x if x.ndim == 1 else x[:, 0] if x.shape[1] == 1 else x[:, 1] - x[:, 0]

    out = [z["ids"].astype(str), z["label"].astype(int), odds(z["logit"])]
    return out + [z["val_ids"].astype(str), z["val_label"].astype(int), odds(z["val_logit"])]


def fuse(evidence: Optional[str], nets: List[str]):
    """One weight per stream and a bias, fitted on validation posts that share no echo with training or test."""
    streams = [load(p) for p in ([evidence] if evidence else []) + list(nets)]
    ids, label, _, val_ids, val_label, _ = streams[0]
    test, val = [], []
    for s in streams:  # align every stream by post id
        at, av = ({k: i for i, k in enumerate(s[j])} for j in (0, 3))
        if set(at) != set(ids) or set(av) != set(val_ids):
            raise ValueError("the streams do not hold the same test / validation posts")
        test.append(s[2][[at[k] for k in ids]])
        val.append(s[5][[av[k] for k in val_ids]])
    if len(streams) == 1:
        logit, weights = test[0], [1.0]
    else:
        lr = LogisticRegression(C=1.0).fit(np.column_stack(val), val_label)
        logit, weights = lr.decision_function(np.column_stack(test)), lr.coef_[0].tolist()
    return {**metrics(logit, label.astype(float)), "weights": weights}, logit, ids, label
