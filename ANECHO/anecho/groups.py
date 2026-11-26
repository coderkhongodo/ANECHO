"""Echo groups: posts that repeat each other (near-duplicate text, or the same image). No labels are used."""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer


def text_links(texts: List[str], threshold: float, chunk: int = 500) -> sp.csr_matrix:
    """Links between posts whose character 2-4-gram tf-idf cosine exceeds the threshold."""
    x = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), max_features=200000,
                        sublinear_tf=True).fit_transform(texts).tocsr()
    blocks = []
    for i in range(0, len(texts), chunk):
        s = x[i:i + chunk] @ x.T
        s.data = (s.data > threshold).astype(np.int8)
        s.eliminate_zeros()
        blocks.append(s)
    return sp.vstack(blocks).tocsr()


def image_links(images: List[Optional[str]], hashes=None) -> sp.csr_matrix:
    """Links between posts with the same image: same file, or same perceptual hash when given."""
    n, row, col, first = len(images), [], [], {}
    for i, name in enumerate(images):
        key = None if name is None else (hashes or {}).get(name, name)
        if key is None:
            continue
        j = first.setdefault(key, i)
        row.append(i)
        col.append(j)
    return sp.csr_matrix((np.ones(len(row), np.int8), (row, col)), shape=(n, n))


def echo_groups(texts, images, threshold: float = 0.4, use_text: bool = True, use_image: bool = True,
                hashes=None) -> np.ndarray:
    graph = sp.csr_matrix((len(texts), len(texts)), dtype=np.int8)
    # An empty or very short text matches nothing reliably: it must not glue posts together.
    keep = np.array([len(t.strip()) >= 8 for t in texts])
    if use_text and keep.any():
        g = text_links([t if k else "" for t, k in zip(texts, keep)], threshold)
        mask = sp.diags(keep.astype(np.int8))
        graph = graph + mask @ g @ mask
    if use_image:
        graph = graph + image_links(images, hashes)
    _, c = connected_components(graph, directed=False)
    return c


def echo_weights(groups: np.ndarray, label: np.ndarray, beta: float) -> np.ndarray:
    """w_i = m_i^-beta (m = group size), rescaled inside each class so that the class totals do not change.

    beta = 0 is ordinary training; beta = 1 gives every group the same total weight within its class, i.e. the
    loss is an average over distinct stories instead of over posts.
    """
    _, inv, size = np.unique(groups, return_inverse=True, return_counts=True)
    w = size[inv].astype(np.float64) ** -beta
    for c in (0, 1):
        m = label == c
        if m.any():
            w[m] *= m.sum() / w[m].sum()
    return w


def effective_size(groups: np.ndarray) -> int:
    return int(len(np.unique(groups)))
