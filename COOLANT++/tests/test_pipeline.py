import dataclasses
import json
import os
import subprocess
import sys

import pytest
import torch

import run_experiments
from coolantpp.config import build_config, load_config, parse_overrides
from coolantpp.data import Collator, NewsDataset, holdout, read_manifest
from coolantpp.encoders import VisualEncoder
from coolantpp.engine import fit, make_optimizer, run
from coolantpp.losses import compute_losses
from coolantpp.metrics import alignment_metrics, classification_metrics, retrieval_at_1
from helpers import tiny_bert_dir, tiny_inputs, tiny_model, write_toy_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# --- config -----------------------------------------------------------------------------

def test_config_defaults_match_table_s2():
    for name in ("weibo", "twitter"):
        c = load_config(os.path.join(ROOT, "configs", name + ".yaml"))
        assert (c.dim, c.num_concepts, c.tau, c.lambda_rf, c.lambda_ca, c.lambda_reg, c.beta,
                c.lr, c.batch_size, c.epochs, c.dropout) == (
            768, 64, 0.07, 0.1, 0.2, 0.1, 0.5, 1e-3, 64, 50, 0.3)
        assert (c.image_size, c.max_tokens, c.visual_encoder) == (224, 512, "resnet50")


def test_config_overrides():
    v = parse_overrides(["lr=1e-4", "backbone_lr=null", "seed=3", "normalize=none"])
    c = build_config(v)
    assert (c.lr, c.backbone_lr, c.seed, c.normalize) == (1e-4, None, 3, "none")
    assert build_config(dataclasses.asdict(c)) == c
    with pytest.raises(KeyError):
        build_config({"lambda": 1})
    for bad in ({"fusion": "x"}, {"amp": 1}, {"seed": 1.5}, {"tau": 0},
                {"concept_bank": "none", "mode": "staged_frozen"}):
        with pytest.raises(ValueError):
            build_config(bad)


# --- metrics ----------------------------------------------------------------------------

def test_fake_is_class_1_and_precision_is_not_swapped_with_recall():
    m = classification_metrics([1, 1, 1, 0], [1, 0, 0, 0])
    assert (m["fake_precision"], m["real_recall"]) == (1.0, 1.0)
    assert m["fake_recall"] == pytest.approx(1 / 3)
    assert m["real_precision"] == pytest.approx(1 / 3)


def test_alignment_metrics():
    a = torch.log_softmax(torch.eye(6) * 20, -1)
    m = alignment_metrics(a, a)
    assert m["r_at_1"] == 1 and m["top1_agreement"] == 1 and m["alignment_kl"] == 0
    assert m["prototype_perplexity_v"] == pytest.approx(6, abs=1e-3)
    collapsed = torch.log_softmax(torch.tensor([[20.0, 0, 0]]).repeat(10, 1), -1)
    m = alignment_metrics(collapsed, collapsed)
    assert m["r_at_1"] == pytest.approx(0.1) and m["prototype_perplexity_v"] < 1.01
    shifted = torch.roll(torch.eye(5), 1, 0)
    assert retrieval_at_1(torch.eye(5), shifted) == 0
    x, y = torch.rand(50, 8), torch.rand(50, 8)
    assert retrieval_at_1(x, y, chunk=7) == pytest.approx(retrieval_at_1(x, y))


# --- data -------------------------------------------------------------------------------

@pytest.mark.parametrize("by", ["random", "event", "time"])
def test_holdout(tmp_path, by):
    records = read_manifest(write_toy_dataset(str(tmp_path)))
    kept, held = holdout(records, 0.25, by, seed=0)
    ids = [r["id"] for r in kept + held]
    assert sorted(ids) == sorted(r["id"] for r in records)
    assert abs(len(held) - 0.25 * len(records)) <= 8
    assert holdout(records, 0.25, by, seed=0) == (kept, held)
    assert holdout(records[::-1], 0.25, by, seed=0)[1] == held[::-1]  # order-independent
    if by == "random":
        assert sum(r["label"] for r in held) * 2 == len(held)
    if by == "event":
        assert not {r["event"] for r in kept} & {r["event"] for r in held}
    if by == "time":
        assert max(r["timestamp"] for r in kept) < min(r["timestamp"] for r in held)


def test_event_holdout_has_both_classes_on_both_sides():
    # events 0-8 are all fake, "big" and "mixed" have both labels (the structure of MediaEval 2015)
    records = [{"id": f"f{e}_{i}", "label": 1, "event": f"e{e}"} for e in range(9) for i in range(30)]
    records += [{"id": f"b{i}", "label": i % 2, "event": "big"} for i in range(3000)]
    records += [{"id": f"m{i}", "label": i % 2, "event": "mixed"} for i in range(150)]
    for seed in range(5):
        kept, held = holdout(records, 0.1, "event", seed)
        assert {r["label"] for r in held} == {r["label"] for r in kept} == {0, 1}
        assert not {r["event"] for r in kept} & {r["event"] for r in held}
    with pytest.raises(ValueError, match="both classes"):
        holdout([r for r in records if r["event"] != "mixed" and r["event"] != "big"], 0.1, "event", 0)


def test_dataset_and_collator(tmp_path):
    from transformers import AutoTokenizer
    records = read_manifest(write_toy_dataset(str(tmp_path / "d")))
    ds = NewsDataset(records, str(tmp_path / "d"), 32)
    assert ds[0]["image"].abs().sum() == 0  # post 0 has no image
    tok = AutoTokenizer.from_pretrained(tiny_bert_dir(str(tmp_path / "bert")))
    batch = Collator(tok, 512)([ds[i] for i in range(4)])
    assert batch["inputs"]["image"].shape == (4, 3, 32, 32)
    assert batch["label"].tolist() == [0, 1, 0, 1]
    long = dict(ds[1], text="alpha " * 500)
    assert Collator(tok, 20)([long])["inputs"]["input_ids"].shape[1] == 20
    ds.records[1]["image"] = "img/absent.png"
    with pytest.raises(RuntimeError, match="absent.png"):
        ds[1]


def test_prepare_weibo(tmp_path):
    """Synthetic files in the layout of the real release (CRLF, two time formats, empty text)."""
    import pickle

    import numpy as np
    from PIL import Image
    root = tmp_path / "weibo"
    for d in ("tweets", "rumor_images", "nonrumor_images"):
        (root / d).mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(root / "rumor_images" / "aa.jpg")
    Image.new("P", (8, 8)).save(root / "nonrumor_images" / "bb.gif")
    (root / "nonrumor_images" / "broken.jpg").write_bytes(b"<html>not an image</html>")

    def post(pid, date, urls, text):
        # field 9 is a 10-digit user id that must not be mistaken for a timestamp
        meta = f"{pid}|user|http://t|null|{date}|true|1|2|3|1404376560|0|1|2|3|web"
        return f"{meta}\r\n{urls}\r\n{text}\r\n"

    files = {
        "train_rumor": post("11", "2015-12-13 17:46", "http://x/zz.jpg|http://x/aa.jpg|null",
                            "谣言\u2028 a\rb"),
        "train_nonrumor": post("22", "1450000000000", "http://x/broken.jpg|http://x/bb.gif|null",
                               "真"),
        "test_nonrumor": post("44", "?", "http://x/bb.gif|null", "真二") + post(
            "11", "2014-08-01 10:00", "http://x/aa.jpg|null", "重复"),
        "test_rumor": post("33", "2015-01-02 00:00", "http://x/none.jpg|null", "无图") + post(
            "55", "2015-01-02 00:00", "http://x/aa.jpg|null", ""),
    }
    for name, content in files.items():
        (root / "tweets" / (name + ".txt")).write_bytes(content.encode("utf-8"))

    def prepare(*extra):
        subprocess.run([sys.executable, "-m", "tools.prepare_weibo", "--root", str(root), *extra],
                       cwd=ROOT, check=True, capture_output=True)
        return {r["id"]: r for r in read_manifest(str(root / "manifest.jsonl"))}

    got = prepare()
    assert set(got) == {"11", "22", "44", "55"}
    assert got["11"]["label"] == 1 and got["11"]["split"] == "train"
    assert got["11"]["image"] == os.path.join("rumor_images", "aa.jpg")
    assert got["11"]["text"] == "谣言\u2028 a\rb" and got["55"]["text"] == ""
    assert got["22"]["image"].endswith("bb.gif")
    # epoch 1450000000 is 2015-12-13 17:46:40 in China; the rumor format has no seconds
    assert got["22"]["timestamp"] == 1450000000 and got["11"]["timestamp"] == 1449999960
    assert got["44"]["timestamp"] is None
    ds = NewsDataset([got["22"]], str(root), 32)
    assert ds[0]["image"].shape == (3, 32, 32)  # palette GIF

    (root / "ev.pickle").write_bytes(pickle.dumps({"11": np.int64(7), "33": np.int64(2)}))
    got = prepare("--keep-missing-image", "--event-pickles", str(root / "ev.pickle"))
    assert got["33"]["image"] is None and got["33"]["event"] == "2"
    assert got["11"]["event"] == "7" and got["22"]["event"] is None

    from tools.prepare_weibo import load_events
    (root / "evil.pickle").write_bytes(pickle.dumps(subprocess.run))
    with pytest.raises(pickle.UnpicklingError, match="blocked"):
        load_events([str(root / "evil.pickle")])


def test_twitter_events():
    from tools.prepare_twitter import event_of, parse_time
    assert parse_time("Tue Mar 11 03: 13: 40 +0000 2014") == 1394507620.0
    cases = {"sandyA_fake_46": "sandy", "sandyB_real_01": "sandy", "boston_fake_03": "boston",
             "sochi_fake_1fake": "sochi", "eclipse_01": "eclipse", "eclipse_video_01": "eclipse",
             "attacks_paris_1": "attacks_paris", "american_soldier_quran_12": "american_soldier_quran"}
    assert {k: event_of(k) for k in cases} == cases


def test_prepare_twitter(tmp_path):
    from PIL import Image
    root = tmp_path / "tw"
    (root / "dev" / "img" / "sandy").mkdir(parents=True)
    (root / "test").mkdir()
    Image.new("RGB", (8, 8)).save(root / "dev" / "img" / "sandy" / "sandyA_fake_46.jpg")
    Image.new("RGB", (8, 8)).save(root / "test" / "eclipse_01.png")
    stamp = "Mon Oct 29 22:34:00 +0000 2012"
    (root / "dev" / "posts.txt").write_text(  # 2016 column names
        "post_id\tpost_text\tuser_id\timage_id(s)\tusername\ttimestamp\tlabel\n"
        f'10\tBig "storm http://t.co/x\\n now\t5\tsandyA_fake_46,other\tu\t{stamp}\tfake\n'
        f"11\tfunny\t5\tsandyA_fake_46\tu\t{stamp}\thumor\n"
        f"12\tno image\t5\tmissing_real_1\tu\t{stamp}\treal\n"
        "13\tbroken row\n")
    (root / "test" / "tweets.txt").write_text(  # 2015 column names, padded image id
        "tweetId\ttweetText\tuserId\timageId(s)\tusername\ttimestamp\tlabel\n"
        f"20\tmoon\t5\teclipse_01 \tu\t{stamp}\treal\n")
    subprocess.run([sys.executable, "-m", "tools.prepare_twitter", "--root", str(root),
                    "--train-posts", "dev/posts.txt", "--test-posts", "test/tweets.txt",
                    "--image-dirs", "dev", "test"], cwd=ROOT, check=True, capture_output=True)
    got = {r["id"]: r for r in read_manifest(str(root / "manifest.jsonl"))}
    assert set(got) == {"10", "20"}
    assert got["10"]["text"] == 'Big "storm now' and got["10"]["event"] == "sandy"
    assert got["10"]["timestamp"] == 1351550040.0
    assert (got["20"]["label"], got["20"]["split"], got["20"]["event"]) == (0, "test", "eclipse")


def test_prepare_twitter_2016_uses_the_2015_image_names(tmp_path):
    from PIL import Image
    root = tmp_path / "tw"
    (root / "d15").mkdir(parents=True)
    (root / "t16").mkdir()
    Image.new("RGB", (8, 8)).save(root / "d15" / "sandyA_fake_46.jpg")
    Image.new("RGB", (8, 8)).save(root / "t16" / "eagle_kid_1.png")
    stamp = "Mon Oct 29 22:34:00 +0000 2012"
    (root / "d15" / "tweets.txt").write_text(
        "tweetId\ttweetText\tuserId\timageId(s)\tusername\ttimestamp\tlabel\n"
        f"10\tstorm\t5\tsandyA_fake_46\tu\t{stamp}\tfake\n")
    (root / "dev.txt").write_text(
        "post_id\tpost_text\tuser_id\timage_id(s)\tusername\ttimestamp\tlabel\n"
        f"10\tstorm\t5\tsandy_fake_60\tu\t{stamp}\tfake\n11\tother\t5\tsandy_fake_61\tu\t{stamp}\tfake\n")
    (root / "test.txt").write_text(
        "post_id\tpost_text\tuser_id\tusername\timage_id\ttimestamp\tlabel\n"
        f"20\tkid\t5\tu\teagle_kid_1\t{stamp}\treal\n")
    subprocess.run([sys.executable, "-m", "tools.prepare_twitter", "--root", str(root), "--train-posts",
                    "dev.txt", "--test-posts", "test.txt", "--image-dirs", "d15", "t16",
                    "--alias-posts", "d15/tweets.txt"], cwd=ROOT, check=True, capture_output=True)
    got = {r["id"]: r for r in read_manifest(str(root / "manifest.jsonl"))}
    assert set(got) == {"10", "20"} and got["10"]["image"].endswith("sandyA_fake_46.jpg")
    assert got["10"]["event"] == "sandy" and got["20"]["event"] == "eagle_kid"


# --- training ---------------------------------------------------------------------------

def test_resnet50_out_dim():
    enc = VisualEncoder("resnet50", pretrained=False)
    assert enc.out_dim == 2048 and enc(torch.randn(2, 3, 64, 64)).shape == (2, 2048)


def test_optimizer_groups_cover_every_parameter_once():
    cfg, model = tiny_model(lr=1e-3, backbone_lr=2e-5)
    opt = make_optimizer(model, cfg)
    ids = [id(p) for g in opt.param_groups for p in g["params"]]
    assert sorted(ids) == sorted(id(p) for p in model.parameters())
    assert [g["lr"] for g in opt.param_groups] == [1e-3, 2e-5]
    cfg.backbone_lr = None
    assert [g["lr"] for g in make_optimizer(model, cfg).param_groups] == [1e-3, 1e-3]


ALL_VARIANTS = sorted({(g, v) for g, vs in run_experiments.GROUPS.items() for v in vs
                       if g != "encoders"})


@pytest.mark.parametrize("group,variant", ALL_VARIANTS)
def test_every_variant_takes_a_step(group, variant):
    cfg, model = tiny_model(**{"num_concepts": 8, **run_experiments.GROUPS[group][variant]})
    label = torch.tensor([0, 1, 0, 1, 1, 0])
    opt = make_optimizer(model, cfg)
    total, _ = compute_losses(model.train()(**tiny_inputs()), label, cfg)
    total.backward()
    opt.step()
    assert torch.isfinite(total)
    assert all(torch.isfinite(p).all() for p in model.parameters())


@pytest.mark.parametrize("mode", ["staged_frozen", "staged_finetune"])
def test_staged_training_bank(mode):
    cfg, model = tiny_model(mode=mode, stage1_epochs=1, epochs=1, selection="last")
    batch = {"ids": list("abcdef"), "inputs": tiny_inputs(),
             "label": torch.tensor([0, 1, 0, 1, 1, 0])}
    snapshots = []
    init = model.bank.prototypes.detach().clone()
    fit(model, [batch], None, cfg, torch.device("cpu"),
        log=lambda s: snapshots.append(model.bank.prototypes.detach().clone()))
    assert not torch.equal(init, snapshots[0])  # stage 1 trains the bank
    assert torch.equal(snapshots[0], snapshots[1]) == (mode == "staged_frozen")


def toy_overrides(tmp_path):
    return [f"manifest={write_toy_dataset(str(tmp_path / 'd'))}",
            f"text_encoder={tiny_bert_dir(str(tmp_path / 'bert'))}", "visual_encoder=resnet18",
            "pretrained=false", "image_size=32", "dim=32", "num_concepts=8", "batch_size=16",
            "num_workers=0", "lr=3e-3", "backbone_lr=1e-3", "epochs=12", "patience=0",
            f"output_dir={tmp_path / 'out'}"]


def test_end_to_end_learns_and_checkpoint_reloads(tmp_path):
    # lambda_cc=0 on purpose: with randomly initialised encoders on 86 posts, L_CC is minimised
    # by assigning every post to one prototype (README, "Prototype collapse"). What is under
    # test here is the pipeline; every other term stays on.
    cfg = load_config(None, toy_overrides(tmp_path) + ["lambda_cc=0"])
    lines = []
    result = run(cfg, log=lines.append)
    assert result["test"]["accuracy"] >= 0.9, "\n".join(lines)
    assert any("train=86 val=10 test=32" in s for s in lines), lines[0]

    out = subprocess.run([sys.executable, "evaluate.py", "--ckpt",
                          os.path.join(cfg.output_dir, "best.pt"),
                          "--dump", str(tmp_path / "dump.npz")],
                         cwd=ROOT, check=True, capture_output=True, text=True).stdout
    again = json.loads(out[out.index("{"):])
    for k, v in result["test"].items():
        assert again[k] == pytest.approx(v, abs=1e-4), k
    import numpy as np
    dump = np.load(tmp_path / "dump.npz")
    assert dump["r"].shape == (32, 32) and dump["log_gate"].shape == (32, 3)


def test_collapse_is_reported(tmp_path):
    """Not a claim about real data: Eq. (1) without normalisation collapses on this toy set."""
    lines = []
    run(load_config(None, toy_overrides(tmp_path) + ["normalize=none", "epochs=3"]),
        log=lines.append)
    assert sum("has collapsed" in s for s in lines) == 1, "\n".join(lines)


def test_same_seed_same_result(tmp_path):
    overrides = toy_overrides(tmp_path) + ["epochs=2"]
    a, b = (run(load_config(None, overrides), log=lambda s: None) for _ in range(2))
    assert a["test"] == b["test"]
    assert a["history"][0]["train"] == b["history"][0]["train"]


def test_run_experiments_aggregates_and_resumes(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("")
    cmd = [sys.executable, "run_experiments.py", "--config", str(cfg), "--group", "gate",
           "--seeds", "1", "2", "--set", *toy_overrides(tmp_path), "epochs=1"]
    first = subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True).stdout
    summary = json.loads((tmp_path / "out" / "gate" / "summary.json").read_text())
    assert set(summary) == {"full", "uniform_gate"} and summary["full"]["accuracy"]["n"] == 2
    assert "alignment_kl" in summary["full"] and "gate_v" not in summary["uniform_gate"]
    second = subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True).stdout
    assert first.count("===") == 4 and "===" not in second  # nothing is re-run
    stale = subprocess.run(cmd + ["tau=0.5"], cwd=ROOT, capture_output=True, text=True)
    assert stale.returncode != 0 and "different config" in stale.stderr
