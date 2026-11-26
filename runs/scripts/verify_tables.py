"""Recompute every results table from the downloaded predictions and compare it, number by number, with
ANECHO/RESULTS.md. Needs only numpy and scikit-learn (no GPU, no data):

    python runs/scripts/verify_tables.py            # from the repository root
"""
import json
import os
import re
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
P = lambda *a: os.path.join(ROOT, *a)  # noqa: E731
FREE = set(open(P("COOLANT++/data/weibo21/test_echofree_ids.txt")).read().split()) \
    if os.path.exists(P("COOLANT++/data/weibo21/test_echofree_ids.txt")) else None


# ---------------------------------------------------------------- predictions and metrics
def load(path):
    z = np.load(path, allow_pickle=True)
    logit = z["logit"].astype(float)
    if logit.ndim == 2:
        logit = logit[:, 1] - logit[:, 0] if logit.shape[1] == 2 else logit[:, 0]
    ids = z["ids"].astype(str)
    o = np.argsort(ids)
    return ids[o], logit[o], z["label"][o].astype(int)


def scores(logit, y):
    p = (logit > 0).astype(int)
    out = {"acc": (p == y).mean()}
    for c, n in ((1, "fake"), (0, "real")):
        tp = ((p == c) & (y == c)).sum()
        pr, rc = tp / max((p == c).sum(), 1), tp / max((y == c).sum(), 1)
        out.update({f"{n}_P": pr, f"{n}_R": rc, f"{n}_F1": 2 * pr * rc / max(pr + rc, 1e-12)})
    out["mF1"] = (out["fake_F1"] + out["real_F1"]) / 2
    out["auc"] = roc_auc_score(y, logit)
    return out


def from_json(path):
    m = json.load(open(path))["test"]
    return {"acc": m["accuracy"], "mF1": m["macro_f1"], "fake_P": m["fake_precision"], "fake_R": m["fake_recall"],
            "fake_F1": m["fake_f1"], "real_P": m["real_precision"], "real_R": m["real_recall"], "real_F1": m["real_f1"],
            "auc": float("nan")}


def runs(paths, keep=None):
    rows = []
    for p in paths:
        if p.endswith(".json"):
            rows.append(from_json(p))
            continue
        ids, logit, y = load(p)
        m = np.ones(len(ids), bool) if keep is None else np.isin(ids, list(keep))
        rows.append(scores(logit[m], y[m]))
    return rows


def mean(rows, k):
    return float(np.mean([r[k] for r in rows])) * 100


def std(rows, k):
    return float(np.std([r[k] for r in rows], ddof=1)) * 100


def correct(paths, keep=None):
    if any(p.endswith(".json") for p in paths):
        return None
    out = []
    for p in paths:
        ids, logit, y = load(p)
        out.append((logit > 0) == y)
    m = np.ones(len(ids), bool) if keep is None else np.isin(ids, list(keep))
    return np.stack(out).mean(0)[m]


# ---------------------------------------------------------------- where every run lives
def base(d, m):
    return [P(f"BASELINES/outputs/{d}/{m}/seed{s}/test_predictions.npz") for s in (1, 2, 3)]


W17 = {"EANN": base("weibo", "eann"), "SpotFake": base("weibo", "spotfake"), "MVAE": base("weibo", "mvae"),
       "MCAN": base("weibo", "mcan"), "CAFE": base("weibo", "cafe"), "FND-CLIP": base("weibo", "fndclip"),
       "COOLANT": [P(f"outputs/coolant/weibo_echo_seed{s}/seed{s}/metrics.json") for s in (1, 2, 3)],
       "Mạng nền": [P(f"ECHO/outputs/official/plain_seed{s}/test_predictions.npz") for s in (1, 2, 3)],
       "COOLANT++": [P(f"COOLANT++/outputs/official_echo/seed{s}/test_predictions.npz") for s in (1, 2, 3)],
       "ANECHO": [P(f"ANECHO/outputs/official_abl/full/seed{s}/test_predictions.npz") for s in (0, 1, 2)],
       "ANECHO + COOLANT++": [P(f"ANECHO/outputs/official/fuse_cpp_seed{s}/test_predictions.npz") for s in (1, 2, 3)]}
W21 = {"EANN": base("weibo21", "eann"), "SpotFake": base("weibo21", "spotfake"), "MVAE": base("weibo21", "mvae"),
       "MCAN": base("weibo21", "mcan"), "CAFE": base("weibo21", "cafe"), "FND-CLIP": base("weibo21", "fndclip"),
       "COOLANT": [P(f"outputs/coolant/w21_seed{s}/seed{s}/test_predictions.npz") for s in (1, 2, 3)],
       "Mạng nền": [P(f"ECHO/outputs/w21/plain_seed{s}/test_predictions.npz") for s in (1, 2, 3)],
       "COOLANT++": [P(f"COOLANT++/outputs/w21/seed{s}/test_predictions.npz") for s in (1, 2, 3)],
       "ANECHO": [P(f"ANECHO/outputs/w21_abl/full/seed{s}/test_predictions.npz") for s in (0, 1, 2)],
       "ANECHO + COOLANT++": [P(f"ANECHO/outputs/w21/fuse_cpp_seed{s}/test_predictions.npz") for s in (1, 2, 3)]}

# Bootstrap exactly as all_metrics.py: one generator (seed 0), 3000 resamples, this order.
rng = np.random.default_rng(0)
BOOT = {}
for title, D, keep in (("17", W17, None), ("21", W21, None), ("21free", W21, FREE)):
    a = correct(D["ANECHO"], keep)
    for k, v in D.items():
        if k in ("ANECHO", "ANECHO + COOLANT++"):
            continue
        c = correct(v, keep)
        if c is None:
            continue
        d = a - c
        n = len(d)
        b = np.array([d[rng.integers(0, n, n)].mean() for _ in range(3000)])
        BOOT[title, k] = (d.mean() * 100, np.percentile(b, 2.5) * 100, np.percentile(b, 97.5) * 100)

# ---------------------------------------------------------------- expected rows, per table heading
EXPECT = {}  # heading -> {row label: [numbers]}


def put(heading, label, numbers):
    EXPECT.setdefault(heading, {})[label] = numbers


DETAIL = ("COOLANT", "Mạng nền", "COOLANT++", "ANECHO", "ANECHO + COOLANT++")  # rows of the "Mọi độ đo" tables
NAMES17 = {"EANN": "EANN (KDD'18)", "SpotFake": "SpotFake (BigMM'19)", "MVAE": "MVAE (WWW'19)", "CAFE": "CAFE (WWW'22)",
           "MCAN": "MCAN (ACL-F'21)", "COOLANT": "COOLANT (MM'23)", "Mạng nền": "Mạng nền (BERT+ResNet+tuyến tính)",
           "COOLANT++": "COOLANT++ (Sci Rep'26)", "FND-CLIP": "FND-CLIP (ICME'23)", "ANECHO": "ANECHO",
           "ANECHO + COOLANT++": "ANECHO + COOLANT++"}
for k, v in W17.items():
    r = runs(v)
    nums = [mean(r, "acc"), std(r, "acc"), mean(r, "mF1"), mean(r, "fake_F1"), mean(r, "real_F1")]
    nums += [] if np.isnan(mean(r, "auc")) else [mean(r, "auc")]
    if ("17", k) in BOOT:
        nums += list(BOOT["17", k])
    elif k == "COOLANT":
        nums += [mean(runs(W17["ANECHO"]), "acc") - mean(r, "acc")]
    put("**Weibo-17 (1.996 bài test)**", NAMES17[k], nums)
    full = [mean(r, x) if j % 2 == 0 else std(r, x) for x in ("acc", "mF1", "fake_P", "fake_R", "fake_F1", "real_P",
                                                               "real_R", "real_F1", "auc") for j in (0, 1)]
    if k in DETAIL:
        put("**Weibo-17 (1.996 bài)**", k, [x for x in full if not np.isnan(x)])
for k, v in W21.items():
    r, rf = runs(v), runs(v, FREE)
    nums = [mean(r, "acc"), std(r, "acc"), mean(r, "mF1"), mean(r, "fake_F1"), mean(r, "real_F1"), mean(r, "auc"),
            mean(rf, "acc")] + (list(BOOT["21", k]) if ("21", k) in BOOT else [])
    put("**Weibo-21 (1.158 bài test; cột \"Mới\" = 841 bài không có tiếng vọng trong train)**", k, nums)
    if k not in DETAIL:
        continue
    put("**Weibo-21, toàn test (1.158 bài)**", k,
        [mean(r, x) if j % 2 == 0 else std(r, x) for x in ("acc", "mF1", "fake_P", "fake_R", "fake_F1", "real_P",
                                                            "real_R", "real_F1", "auc") for j in (0, 1)])
    put("**Weibo-21, phần không tiếng vọng (841 bài)**", k,
        [mean(rf, x) if j % 2 == 0 else std(rf, x) for x in ("acc", "mF1", "fake_F1", "real_F1", "auc") for j in (0, 1)])

# Weibo-17 detail table: mean, std, three runs, macro-F1
H = "## Weibo, test chính thức (1.996 bài)"
for label, k in (("COOLANT (MM'23)", "COOLANT"), ("Mạng nền (encoder COOLANT++ + một lớp tuyến tính)", "Mạng nền"),
                 ("COOLANT++ (Sci Rep 2026, tái hiện)", "COOLANT++"), ("ANECHO", "ANECHO"),
                 ("ANECHO ghép COOLANT++ (validation seed 0)", "ANECHO + COOLANT++")):
    r = runs(W17[k])
    nums = [mean(r, "acc")] + ([std(r, "acc")] if k != "COOLANT" else []) + [x["acc"] * 100 for x in r] + [mean(r, "mF1")]
    put(H, label, nums)

# Ablations: mean accuracy over the three hold-outs and the difference with the full model
ABL17 = {"ANECHO đầy đủ": "full", "Học bằng bỏ từng bài (leave-one-out thường)": "loo",
         "Nhóm ngẫu nhiên cùng cỡ với nhóm tiếng vọng": "random", "Không học: trọng số bằng nhau": "nolearn",
         "Bỏ nhân tích chữ x ảnh": "nocross", "Bỏ ảnh": "no_image", "Bỏ n-gram ký tự": "no_lexical",
         "Bỏ các tầng BERT trên chữ gốc": "no_text", "Bỏ BERT trên chữ bỏ định dạng": "no_neutral",
         "Bỏ thống kê văn phong": "no_form", "Chỉ BERT": "only_text", "Chỉ n-gram ký tự": "only_lexical",
         "Chỉ ảnh": "only_image"}
full17 = mean(runs([P(f"ANECHO/outputs/official_abl/full/seed{s}/test_predictions.npz") for s in range(3)]), "acc")
for label, v in ABL17.items():
    a = mean(runs([P(f"ANECHO/outputs/official_abl/{v}/seed{s}/test_predictions.npz") for s in range(3)]), "acc")
    put("### Ablation (test chính thức, TB 3 lần giữ lại)", label, [a] + ([] if v == "full" else [a - full17]))
ABL21 = {"ANECHO đầy đủ": "full", "Bỏ từng bài (leave-one-out)": "loo", "Nhóm ngẫu nhiên cùng cỡ": "random",
         "Không học: trọng số bằng nhau": "nolearn", "Bỏ nhân tích chữ x ảnh": "nocross", "Bỏ ảnh": "no_image",
         "Bỏ n-gram ký tự": "no_lexical", "Bỏ các tầng BERT trên chữ gốc": "no_text",
         "Bỏ BERT trên chữ bỏ định dạng": "no_neutral", "Bỏ thống kê văn phong": "no_form"}
f21 = [P(f"ANECHO/outputs/w21_abl/full/seed{s}/test_predictions.npz") for s in range(3)]
for label, v in ABL21.items():
    paths = [P(f"ANECHO/outputs/w21_abl/{v}/seed{s}/test_predictions.npz") for s in range(3)]
    a, af = mean(runs(paths), "acc"), mean(runs(paths, FREE), "acc")
    nums = [a, af] if v == "full" else [a - mean(runs(f21), "acc")]
    put("### Ablation (TB 3 lần giữ lại; so với bản đầy đủ, KTC 95% bootstrap theo bài)", label, nums)
put("### Ablation (TB 3 lần giữ lại; so với bản đầy đủ, KTC 95% bootstrap theo bài)", "Chỉ BERT / chỉ n-gram / chỉ ảnh",
    [mean(runs([P(f"ANECHO/outputs/w21_abl/{v}/seed{s}/test_predictions.npz") for s in range(3)]), "acc")
     for v in ("only_text", "only_lexical", "only_image")]
    + [mean(runs([P(f"ANECHO/outputs/w21_abl/{v}/seed{s}/test_predictions.npz") for s in range(3)], FREE), "acc")
       for v in ("only_text", "only_lexical", "only_image")])

# Twitter
HT = "## Twitter (MediaEval 2016), test chính thức (1.117 bài, 104 ảnh, 25 sự kiện mới)"
tw = {"COOLANT": [P(f"outputs/coolant/twitter2016_seed{s}/seed{s}/metrics.json") for s in (1, 2, 3)],
      "COOLANT++ (lượt 1)": [P(f"COOLANT++/outputs/official_tw/seed{s}/metrics.json") for s in (1, 2, 3)],
      "COOLANT++ (lượt 2, cùng lệnh, giữ logit)": [P(f"COOLANT++/outputs/official_tw_keep/seed{s}/test_predictions.npz")
                                                  for s in (1, 2, 3)],
      "ANECHO (echo, cap 10)": [P(f"ANECHO/outputs/official_tw/anecho/seed{s}/test_predictions.npz") for s in range(3)],
      "ANECHO, bỏ nguyên sự kiện*": [P(f"ANECHO/outputs/official_tw/anecho_event/seed{s}/test_predictions.npz")
                                     for s in range(3)],
      "ANECHO, bỏ từng bài*": [P(f"ANECHO/outputs/official_tw/anecho_post/seed{s}/test_predictions.npz") for s in range(3)]}
for label, paths in tw.items():
    if paths[0].endswith(".json") and "COOLANT++" in label:  # COOLANT++ metrics.json keeps classification metrics only
        r = [{"acc": json.load(open(p))["test"]["accuracy"], "mF1": json.load(open(p))["test"]["macro_f1"],
              "auc": float("nan")} for p in paths]
    else:
        r = runs(paths)
    nums = [mean(r, "acc")] + [x["acc"] * 100 for x in r] + [mean(r, "mF1")]
    put(HT, label, nums + ([] if np.isnan(mean(r, "auc")) else [mean(r, "auc") / 100]))


# ---------------------------------------------------------------- compare with RESULTS.md
NUM = re.compile(r"[+\-−]?\d+\.\d+")


def tables(path):
    out, heading, current = {}, None, None
    for line in open(path, encoding="utf-8"):
        s = line.rstrip("\n")
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if heading and not set(cells[0]) <= set("-: "):
                out.setdefault(heading, {})[cells[0].replace("**", "").strip()] = " | ".join(cells[1:])
            continue
        if s.startswith("#") or (s.startswith("**") and s.endswith("**")):
            heading = s.strip()
    return out


found = tables(P("ANECHO/RESULTS.md"))
checked = bad = 0
for heading, rows in EXPECT.items():
    if heading not in found:
        print(f"MISSING TABLE {heading}")
        bad += 1
        continue
    for label, nums in rows.items():
        text = found[heading].get(label)
        if text is None:
            print(f"MISSING ROW   {heading} / {label}")
            bad += 1
            continue
        tokens = NUM.findall(text)
        for i, x in enumerate(nums):
            checked += 1
            if i >= len(tokens):
                print(f"SHORT ROW     {heading} / {label}: expected {len(nums)} numbers, found {len(tokens)}")
                bad += 1
                break
            tok = tokens[i].replace("−", "-")
            tol = 0.5 * 10 ** -len(tok.split(".")[1]) + 1e-9
            if abs(float(tok) - x) > tol:
                print(f"MISMATCH      {heading} / {label} #{i}: RESULTS.md {tokens[i]} vs recomputed {x:.4f}")
                bad += 1
print(f"{checked} numbers checked, {bad} problems")
sys.exit(1 if bad else 0)

raise SystemExit(bool(bad))
