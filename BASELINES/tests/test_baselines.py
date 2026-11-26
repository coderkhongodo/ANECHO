import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

import baselines  # noqa: F401
from helpers import tiny_bert_dir, write_toy_dataset
from baselines.engine import fit_predict, run
from baselines.features import dct_histogram, extract
from baselines.models import NEEDS, TextCNN, build

MODELS = sorted(NEEDS)


def toy_features(n=240, seed=0, signal=3.0):
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 2, (n,), generator=g)
    s = (2 * y - 1).float()[:, None] * signal
    lengths = torch.randint(2, 9, (n,), generator=g)
    mask = torch.arange(8)[None] < lengths[:, None]
    tokens = torch.randn(n, 8, 16, generator=g)
    tokens[:, :, 0] += s
    tokens = tokens * mask[..., None]
    feats = {"tokens": tokens.half(), "mask": mask, "cls": torch.randn(n, 16, generator=g),
             "pooled": torch.randn(n, 24, generator=g), "regions": torch.randn(n, 4, 24, generator=g).half(),
             "dct": torch.rand(n, 64, 32, generator=g), "clip_txt": torch.randn(n, 12, generator=g),
             "clip_img": torch.randn(n, 12, generator=g)}
    for k in ("cls", "pooled", "clip_txt", "clip_img"):
        feats[k][:, :1] += s
    feats["regions"][:, :, 0] += s.half()
    return feats, y


@pytest.mark.parametrize("name", MODELS)
def test_every_model_learns_a_separable_toy_problem(name):
    feats, y = toy_features()
    feats = {k: feats[k] for k in NEEDS[name]}
    idx = torch.arange(len(y))
    events = torch.randint(0, 4, (len(y),)) if name == "eann" else None
    epochs = 40 if name == "mvae" else 15  # the KL term slows the variational model down on 160 posts
    _, test, info = fit_predict(name, feats, y, idx[:160], idx[160:200], idx[200:], epochs=epochs, patience=epochs,
                                batch_size=32, events=events, log=lambda *_: None)
    assert ((test > 0).long() == y[200:]).float().mean() > 0.9
    assert 1 <= info["best_epoch"] <= info["epochs_run"] <= epochs


@pytest.mark.parametrize("name", ["cafe", "mcan", "mvae"])
def test_test_labels_are_never_read(name):
    feats, y = toy_features(n=120)
    feats = {k: feats[k] for k in NEEDS[name]}
    idx = torch.arange(len(y))
    a = fit_predict(name, feats, y, idx[:80], idx[80:100], idx[100:], epochs=3, log=lambda *_: None)[1]
    flipped = y.clone()
    flipped[100:] = 1 - flipped[100:]
    b = fit_predict(name, feats, flipped, idx[:80], idx[80:100], idx[100:], epochs=3, log=lambda *_: None)[1]
    assert torch.equal(a, b)


@pytest.mark.parametrize("name", MODELS)
def test_a_reloaded_checkpoint_predicts_exactly_the_same(name):
    from baselines.engine import scores
    feats, y = toy_features(n=120)
    feats = {k: feats[k] for k in NEEDS[name]}
    idx = torch.arange(len(y))
    events = torch.randint(0, 4, (len(y),)) if name == "eann" else None
    _, test, info = fit_predict(name, feats, y, idx[:80], idx[80:100], idx[100:], epochs=2, events=events,
                                log=lambda *_: None)
    torch.manual_seed(123)  # a fresh process would start from another random state
    fresh = build(name, feats, 4 if name == "eann" else 2)
    fresh.load_state_dict(info["model"].state_dict())
    assert torch.equal(scores(fresh, feats, idx[100:]), test)


def test_text_cnn_ignores_padding():
    torch.manual_seed(0)
    net = TextCNN(6, 4, (1, 2, 4), 5).eval()
    x, mask = torch.randn(3, 7, 6), torch.tensor([[1] * 7, [1] * 3 + [0] * 4, [1] * 2 + [0] * 5]).bool()
    y = x.clone()
    y[~mask] = 100.0
    assert torch.allclose(net(x, mask), net(y, mask))  # short texts: windows longer than the text count as zero


def test_dct_histogram_of_a_flat_image_has_only_the_dc_term_away_from_zero():
    h = dct_histogram(np.full((32, 32), 128.0, np.float32))
    assert h.shape == (64, 32) and np.allclose(h.sum(1), 1)
    assert h[0].argmax() > 16 and all(h[k].argmax() == 16 for k in range(1, 64))


class TinyRegions(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 8, 3, stride=4), nn.ReLU(), nn.AdaptiveAvgPool2d(2))

    def forward(self, x):
        return self.net(x)


def test_end_to_end_on_a_toy_manifest(tmp_path):
    from transformers import AutoTokenizer, BertModel
    from helpers import tiny_bert_config

    manifest = write_toy_dataset(str(tmp_path / "data"))
    bert = tiny_bert_dir(str(tmp_path / "bert"))
    models = dict(text_model=BertModel(tiny_bert_config()), tokenizer=AutoTokenizer.from_pretrained(bert),
                  image_net=TinyRegions(), max_len=12)
    for name in ("spotfake", "eann"):
        cfg = SimpleNamespace(manifest=manifest, text_encoder=bert, model=name, clip=None, seed=1, epochs=3,
                              patience=3, batch_size=16, val_ratio=0.2, events=4, cache_dir=str(tmp_path / "cache"),
                              output_dir=str(tmp_path / "out" / name))
        result = run(cfg, log=lambda *_: None, **models)
        assert set(result["test"]) >= {"accuracy", "macro_f1", "auroc"}
        z = np.load(os.path.join(cfg.output_dir, "test_predictions.npz"))
        assert len(z["ids"]) == 32 and len(z["val_ids"]) > 0
        assert not set(z["val_ids"]) & set(z["ids"])
        assert json.load(open(os.path.join(cfg.output_dir, "metrics.json")))["best_epoch"] >= 1
        assert torch.load(os.path.join(cfg.output_dir, "model.pt"))["model"] == name
    feats = extract([json.loads(l) for l in open(manifest)], str(tmp_path / "data"), bert, "cpu",
                    str(tmp_path / "cache"), max_len=12)
    assert feats["tokens"].shape == (128, 12, 32) and feats["regions"].shape == (128, 4, 8)
    assert not feats["has_image"][0] and np.all(np.asarray(feats["regions"][0]) == 0)


def test_build_rejects_unknown_models():
    feats, _ = toy_features(n=4)
    with pytest.raises(ValueError):
        build("nope", feats)
