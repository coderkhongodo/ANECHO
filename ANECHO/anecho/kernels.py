"""One cosine matrix per view. Standardisation and vocabularies come from the fitting posts only."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

TEXT = ("raw0", "raw1", "raw2", "raw3", "raw4")
NEUTRAL = ("neutral1", "neutral3")
IMAGE = ("stage2", "stage3", "stage4")
LEXICAL = ("lex12", "lex24")
VIEWS = TEXT + NEUTRAL + IMAGE + ("form",) + LEXICAL
FAMILIES = {"text": TEXT, "neutral": NEUTRAL, "image": IMAGE, "form": ("form",), "lexical": LEXICAL}


def _unit(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)


def cosines(feats: Dict[str, np.ndarray], texts: List[str], fit: np.ndarray, query: Sequence[np.ndarray],
            views: Sequence[str], device) -> Dict[str, Tuple[torch.Tensor, ...]]:
    """view -> (fit x fit, query_0 x fit, query_1 x fit, ...) cosine similarities, float32 on ``device``."""
    has, out = feats["has_image"].astype(bool), {}
    for name in views:
        if name in LEXICAL:
            lo, hi = int(name[3]), int(name[4])
            v = TfidfVectorizer(analyzer="char", ngram_range=(lo, hi), min_df=min(2, len(fit)), sublinear_tf=True)
            a = v.fit_transform([texts[i] for i in fit])
            b = [v.transform([texts[i] for i in q]) for q in query]
            mats = [(a @ a.T).toarray()] + [(x @ a.T).toarray() for x in b]
        else:
            x = feats[name].astype(np.float64)
            ref = fit[has[fit]] if name in IMAGE and has[fit].any() else fit
            x = np.clip((x - x[ref].mean(0)) / (x[ref].std(0) + 1e-6), -8, 8)
            if name in IMAGE:
                x = x * has[:, None]  # a missing image is neutral: cosine 0 with everything
            x = _unit(x)
            mats = [x[fit] @ x[fit].T] + [x[q] @ x[fit].T for q in query]
        out[name] = tuple(torch.tensor(m.astype(np.float32), device=device) for m in mats)
    return out
