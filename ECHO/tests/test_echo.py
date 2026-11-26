import os

import numpy as np
import pytest
import torch

import echofnd  # noqa: F401
from helpers import TinyVisual, tiny_bert_config, tiny_bert_dir, write_toy_dataset
from coolantpp.encoders import TextEncoder
from echofnd.config import build_config, load_config
from echofnd.data import neutral
from echofnd.engine import Mates, Net, run
from echofnd.evidence import lexical, neighbour_vote
from echofnd.groups import echo_groups, echo_weights, effective_size

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RUMOUR = "the old bridge in the city centre collapsed this morning and nobody was hurt"
OTHER = "scientists announced a new kind of battery that charges in five minutes"


def test_near_duplicates_share_a_group_and_other_stories_do_not():
    texts = [RUMOUR, RUMOUR + " !!", "URGENT " + RUMOUR, OTHER, "a completely different thing about football tonight"]
    c = echo_groups(texts, [None] * 5, threshold=0.4)
    assert c[0] == c[1] == c[2] and len({c[0], c[3], c[4]}) == 3


def test_same_image_links_posts_and_can_be_switched_off():
    texts = [RUMOUR, OTHER, "a completely different thing about football tonight"]
    images = ["x.png", "x.png", "y.png"]
    assert echo_groups(texts, images)[0] == echo_groups(texts, images)[1]
    c = echo_groups(texts, images, use_image=False)
    assert len(set(c)) == 3
    assert len(set(echo_groups(texts, [None] * 3))) == 3  # a missing image links nothing


def test_perceptual_hashes_can_link_different_files():
    texts = [RUMOUR, OTHER]
    assert len(set(echo_groups(texts, ["a.png", "b.png"], hashes={"a.png": "h", "b.png": "h"}))) == 1


def test_empty_texts_never_glue_posts_together():
    assert len(set(echo_groups(["", "", "hi", "hi"], [None] * 4))) == 4


def test_groups_are_label_free_and_order_independent():
    texts = [RUMOUR, OTHER, RUMOUR + "!", "third story about a dog that learned to swim in the river"]
    a = echo_groups(texts, [None] * 4)
    order = [2, 0, 3, 1]
    b = echo_groups([texts[i] for i in order], [None] * 4)
    same = lambda g: [[g[i] == g[j] for j in range(4)] for i in range(4)]  # noqa: E731
    inv = [b[order.index(i)] for i in range(4)]
    assert same(a) == same(inv)


def test_weights_keep_the_class_totals_and_equalise_groups():
    groups = np.array([0] * 6 + [1] * 2 + [2] + [3] * 5 + [4])
    y = np.array([1] * 9 + [0] * 6)
    w = echo_weights(groups, y, 1.0)
    for c in (0, 1):
        assert w[y == c].sum() == pytest.approx((y == c).sum())
    per_group = [w[(groups == g) & (y == c)].sum() for c in (0, 1) for g in np.unique(groups[y == c])]
    assert per_group[0] == pytest.approx(per_group[1]) and per_group[2] == pytest.approx(per_group[3])
    assert (echo_weights(groups, y, 0.0) == 1).all()
    half = echo_weights(groups, y, 0.5)
    assert w[0] < half[0] < 1 < half[8] < w[8]  # beta interpolates between posts and stories
    assert effective_size(groups) == 5


def test_mates_come_from_the_same_group():
    groups = np.array([0, 0, 0, 1, 2, 2])
    m, g = Mates(groups), torch.Generator().manual_seed(0)
    for _ in range(20):
        mate = m.draw(torch.arange(6), g)
        assert (groups[mate.numpy()] == groups).all() and mate[3] == 3
        assert all(int(mate[i]) != i for i in (0, 1, 2, 4, 5))


def make_net(cfg):
    return Net(cfg, TinyVisual(), TextEncoder(pretrained=False, hf_config=tiny_bert_config()))


def cfg_for(tmp_path, **kw):
    return build_config({**dict(manifest=write_toy_dataset(str(tmp_path / "d")), val_by="random",
                                text_encoder=tiny_bert_dir(str(tmp_path / "b")), pretrained=False, image_size=32,
                                dim=24, batch_size=16, amp=False, lr=1e-2, backbone_lr=1e-3, epochs=10, patience=0,
                                echo_threshold=0.95, output_dir=str(tmp_path / "o")), **kw})


@pytest.mark.parametrize("kw", [{"beta": 0.0}, {"beta": 0.5}, {"beta": 1.0}, {"beta": 1.0, "consistency": 1.0},
                                {"beta": 1.0, "ema": 0.9}, {"beta": 1.0, "echo_image": False}])
def test_every_variant_learns(tmp_path, kw):
    assert run(cfg_for(tmp_path, **kw), log=lambda s: None, make_net=make_net)["test"]["accuracy"] >= 0.9


def test_beta_zero_is_ordinary_training(tmp_path):
    a = run(cfg_for(tmp_path, beta=0.0, epochs=2), log=lambda s: None, make_net=make_net)
    b = run(cfg_for(tmp_path, beta=0.0, epochs=2, echo_text=False, echo_image=False), log=lambda s: None,
            make_net=make_net)
    assert [h["loss"] for h in a["history"]] == pytest.approx([h["loss"] for h in b["history"]])


def test_dev_mode_never_loads_the_test_posts(tmp_path, monkeypatch):
    import echofnd.engine as E
    seen, real_posts = [], E.Posts
    monkeypatch.setattr(E, "Posts", lambda rec, *a: seen.extend(r["split"] for r in rec) or real_posts(rec, *a))
    out = run(cfg_for(tmp_path, dev=True, epochs=1), log=lambda s: None, make_net=make_net)
    assert set(seen) == {"train"} and "test" not in out


@pytest.mark.parametrize("kw", [dict(modality="text"), dict(modality="image"), dict(text_form="neutral"), dict(text_form="dual"),
                                dict(consistency=1.0, mate="self")])
def test_diagnostic_variants_run(tmp_path, kw):
    out = run(cfg_for(tmp_path, epochs=1, **kw), log=lambda s: None, make_net=make_net)
    assert 0 <= out["test"]["accuracy"] <= 1


def test_neutral_text_keeps_words_and_drops_form():
    assert neutral("【重要！】夏天 #热# @新华社 O网页链接 http://t.cn/a 哈") == "重要，夏天，热，哈"
    assert neutral("OMG! #sandy http://t.co/x @bob New York, NY :(") == "OMG sandy New York NY"


@pytest.mark.parametrize("kw", [dict(evidence="stack"), dict(evidence="offset"), dict(evidence="joint"),
                                dict(evidence="stack", text_form="dual"),
                                dict(evidence="offset", exclude=False), dict(evidence="offset", consistency=1.0)])
def test_evidence_variants_run(tmp_path, kw):
    out = run(cfg_for(tmp_path, epochs=2, neighbours=3, **kw), log=lambda s: None, make_net=make_net)
    assert {"stack", "evidence_only"} <= set(out) and 0 <= out["stack"]["accuracy"] <= 1


def test_a_training_post_never_sees_its_own_echo():
    rng = np.random.default_rng(0)
    words = ["".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz"), 6)) for _ in range(400)]
    stories = [" ".join(rng.choice(words, 12)) for _ in range(40)]
    text = [s + " " + str(j) for s in stories for j in range(5)]
    groups = np.repeat(np.arange(40), 5)
    y = np.repeat(rng.permutation(np.arange(40) % 2), 5)  # the label is a coin flip per story: nothing generalises
    from sklearn.metrics import roc_auc_score
    for j, name in enumerate(("vote", "top", "linear")):
        honest = roc_auc_score(y, lexical(text, y, groups, k=5)[:, j])
        naive = roc_auc_score(y, lexical(text, y, groups, k=5, exclude=False)[:, j])
        if name != "top":
            assert naive > 0.95 and 0.2 < honest < 0.8, (name, naive, honest)


def test_excluding_a_group_changes_only_that_group():
    sim = np.array([[0.9, 0.1, 0.2], [0.3, 0.8, 0.1]])
    vote, top = neighbour_vote(sim, np.array([0, 1, 2]), np.array([1.0, 0.0, 0.0]), 1, own=np.array([0, 1]))
    assert vote.tolist() == [0.0, 1.0] and top.tolist() == [0.2, 0.3]


def test_trace_is_refused_outside_development_folds(tmp_path):
    with pytest.raises(ValueError):
        build_config({"manifest": "data/manifest_echo.jsonl", "trace": True})
    assert build_config({"manifest": "data/manifest_echo_dev0.jsonl", "trace": True}).trace


def test_configs():
    for name in ("weibo", "twitter"):
        c = load_config(os.path.join(ROOT, "configs", name + ".yaml"))
        assert (c.dim, c.lr, c.backbone_lr, c.batch_size, c.dropout, c.visual_encoder) == (
            768, 1e-3, 2e-5, 64, 0.3, "resnet50")
    with pytest.raises(ValueError):
        build_config({"beta": 2})
