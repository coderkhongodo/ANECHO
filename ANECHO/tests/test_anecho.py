import json
import os

import numpy as np
import pytest
import torch
import torchvision

import anecho  # noqa: F401
from helpers import tiny_bert_config, tiny_bert_dir, write_toy_dataset
from anecho.config import build_config, load_config
from anecho.engine import capped, left_out, resolve_views, run
from anecho.features import form, neutral
from anecho.kernels import FAMILIES, VIEWS, cosines
from anecho.model import KernelEvidence, held_out

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def toy_kernel(n=40, seed=0):
    x = torch.tensor(np.random.default_rng(seed).normal(size=(n, 5)), dtype=torch.float64)
    return torch.exp(-torch.cdist(x, x) ** 2 / 5) + 0.3


@pytest.mark.parametrize("sizes", [[1] * 40, [5] * 8, [20, 1, 1, 3, 15]])
def test_closed_form_equals_refitting_without_the_group(sizes):
    k, lam = toy_kernel(), 0.4
    y = torch.tensor(np.random.default_rng(1).choice([-1.0, 1.0], 40))
    g = torch.tensor(np.repeat(np.arange(len(sizes)), sizes))
    f = held_out(k, lam, y, (g[:, None] == g[None]).double())
    for b in g.unique():
        out, keep = g == b, g != b
        a = torch.linalg.solve(k[keep][:, keep] + lam * torch.eye(int(keep.sum()), dtype=k.dtype), y[keep])
        assert torch.allclose(f[out], k[out][:, keep] @ a, atol=1e-4)


def stories(n=40, copies=5, seed=0):
    """Near-copies in groups; the label is a coin flip per story, so nothing generalises to a new story."""
    rng = np.random.default_rng(seed)
    centre = rng.normal(size=(n, 30))
    x = np.repeat(centre, copies, 0) + 0.05 * rng.normal(size=(n * copies, 30))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.repeat(rng.permutation(np.arange(n) % 2), copies)
    cos = {"raw3": (torch.tensor((x @ x.T).astype(np.float32)),) * 2}
    return cos, y.astype(float), np.repeat(np.arange(n), copies)


def test_leave_echo_out_is_not_fooled_by_copies():
    cos, y, g = stories()
    honest = KernelEvidence(["raw3"], steps=40).fit(cos, y, g).history[-1]
    naive = KernelEvidence(["raw3"], steps=40).fit(cos, y, np.arange(len(y))).history[-1]
    assert naive < 0.1 and honest > 0.6


def test_learning_lowers_the_objective_and_ignores_a_noise_view():
    rng = np.random.default_rng(0)
    y = np.arange(120) % 2
    good = rng.normal(size=(120, 10))
    good[:, 0] += 3 * (2 * y - 1)
    bad = rng.normal(size=(120, 10))
    unit = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)  # noqa: E731
    cos = {n: (torch.tensor((unit(a) @ unit(a).T).astype(np.float32)),) * 2 for n, a in (("raw3", good), ("form", bad))}
    m = KernelEvidence(["raw3", "form"], steps=60).fit(cos, y.astype(float), np.arange(120))
    assert m.history[-1] < m.history[0] and m.weights()["raw3"] > m.weights()["form"]


def test_product_kernels_solve_an_interaction():
    rng = np.random.default_rng(0)
    a, b = rng.choice([-1, 1], 200), rng.choice([-1, 1], 200)
    y = (a * b > 0).astype(float)
    mk = lambda s: torch.tensor(np.outer(s, s).astype(np.float32))  # noqa: E731
    cos = {"raw3": (mk(a),) * 2, "stage4": (mk(b),) * 2}
    acc = [np.mean((KernelEvidence(["raw3", "stage4"], p, steps=40).fit(cos, y, np.arange(200)).predict(cos, 1) > 0) == y)
           for p in ([], [("raw3", "stage4")])]
    assert acc[0] < 0.7 and acc[1] > 0.95


def models(tmp_path):
    from transformers import BertModel
    torch.manual_seed(0)
    return {"text": {"model": BertModel(tiny_bert_config())},
            "image": {"net": torchvision.models.resnet18(weights=None), "size": 32}}


def cfg_for(tmp_path, **kw):
    return build_config({**dict(manifest=write_toy_dataset(str(tmp_path / "d")),
                                text_encoder=tiny_bert_dir(str(tmp_path / "b")), steps=25, echo_threshold=0.95,
                                cache_dir=str(tmp_path / "c"), output_dir=str(tmp_path / "o")), **kw})


@pytest.mark.parametrize("kw", [{}, {"groups": "post"}, {"groups": "random"}, {"cross": True}, {"learn": False},
                                {"views": "text,lexical"}, {"cap": 1}, {"views": "lex12"}])
def test_every_variant_runs(tmp_path, kw):
    out = run(cfg_for(tmp_path, **kw), log=lambda s: None, **models(tmp_path))
    assert out["test"]["accuracy"] >= 0.8 and os.path.exists(tmp_path / "o" / "metrics.json")
    state = torch.load(tmp_path / "o" / "model.pt")
    assert len(state["alpha"]) == len(state["train_ids"]) and state["views"]


def test_image_only_runs_and_missing_images_are_neutral(tmp_path):
    assert 0 <= run(cfg_for(tmp_path, views="image"), log=lambda s: None, **models(tmp_path))["test"]["accuracy"] <= 1
    feats = {"stage4": np.random.default_rng(0).normal(size=(6, 8)), "has_image": np.array([1, 1, 1, 1, 0, 0])}
    feats["stage4"][4:] = 0
    c = cosines(feats, [""] * 6, np.arange(6), [], ["stage4"], "cpu")["stage4"][0]
    assert c[4].abs().max() == 0 and c[5].abs().max() == 0


def test_test_labels_do_not_change_predictions(tmp_path):
    cfg = cfg_for(tmp_path)
    run(cfg, log=lambda s: None, **models(tmp_path))
    a = np.load(tmp_path / "o" / "test_predictions.npz")["logit"]
    rows = [json.loads(x) for x in open(cfg.manifest)]
    with open(cfg.manifest, "w") as f:
        for r in rows:
            f.write(json.dumps({**r, "label": 1 - r["label"] if r["split"] == "test" else r["label"]}) + "\n")
    run(cfg, log=lambda s: None, **models(tmp_path))
    assert np.allclose(a, np.load(tmp_path / "o" / "test_predictions.npz")["logit"])


def test_validation_split_and_fusion(tmp_path):
    from anecho.fusion import fuse
    cfg = cfg_for(tmp_path)
    rows = [json.loads(x) for x in open(cfg.manifest)]
    with open(cfg.manifest, "w") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps({**r, "event": f"e{i // 2}"}) + "\n")
    out = run(cfg_for_same(cfg, val_ratio=0.2), log=lambda s: None, **models(tmp_path))
    z = np.load(tmp_path / "o" / "test_predictions.npz")
    assert len(z["val_ids"]) > 5 and not set(z["val_ids"]) & set(z["ids"])
    alone = fuse(str(tmp_path / "o"), [])[0]
    assert alone["accuracy"] == out["test"]["accuracy"]
    os.makedirs(tmp_path / "net")
    order = np.random.default_rng(0).permutation(len(z["ids"]))  # another order: streams are matched by id
    logit = np.stack([np.zeros(len(order)), z["logit"][order]], 1)
    np.savez(tmp_path / "net" / "test_predictions.npz", ids=z["ids"][order], label=z["label"][order], logit=logit,
             val_ids=z["val_ids"], val_label=z["val_label"], val_logit=z["val_logit"])
    both = fuse(str(tmp_path / "o"), [str(tmp_path / "net")])[0]
    assert both["accuracy"] >= alone["accuracy"] - 0.05 and len(both["weights"]) == 2


def cfg_for_same(cfg, **kw):
    import dataclasses
    return build_config({**dataclasses.asdict(cfg), **kw})


def test_groups_and_cap(tmp_path):
    train = [{"text": t, "image": None, "event": e} for t, e in
             [("the old bridge collapsed this morning", "a")] * 3 + [("a dog learned to swim in the river", "b")] * 2]
    sizes = lambda g: sorted(np.unique(g, return_counts=True)[1].tolist())  # noqa: E731
    for kind, want in (("echo", [2, 3]), ("random", [2, 3]), ("event", [2, 3]), ("post", [1] * 5)):
        assert sizes(left_out(build_config({"groups": kind}), train)) == want
    assert len(capped(np.array([0, 0, 0, 1, 2]), 1, 0)) == 3 and capped(np.arange(3), 0, 0) is None


def test_text_helpers_and_views():
    assert neutral("【重要！】夏天 #热# @新华社 O网页链接 http://t.cn/a 哈") == "重要，夏天，热，哈"
    assert len(form("【a】b")) == len(form("")) and all(np.isfinite(form("")))
    assert set(resolve_views("text,image")) == set(FAMILIES["text"] + FAMILIES["image"])
    assert resolve_views("text,neutral,image,form,lexical") == list(VIEWS)
    with pytest.raises(ValueError):
        resolve_views("nothing")


def test_configs():
    for name in ("weibo", "twitter"):
        c = load_config(os.path.join(ROOT, "configs", name + ".yaml"))
        assert c.groups == "echo" and c.learn and not c.cross
    with pytest.raises(ValueError):
        build_config({"groups": "x"})
    with pytest.raises(KeyError):
        build_config({"nope": 1})
