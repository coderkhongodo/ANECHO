"""Weibo-21 with images -> manifest.jsonl

Weibo-21 (Nan et al., CIKM 2021, MDFEND) is released as text only. Its posts, with their image URLs, are also part
of MCFEND (Li et al., WWW 2024; public archive MCFEND.7z, file mcfend/news.csv, platform == "微博").
This tool keeps the official MDFEND split (github.com/kennqiang/MDFEND-Weibo21, data/{train,val,test}.pkl),
matches every post to MCFEND by its text, and downloads the first image that still loads.

  official train + val -> "train" (every method carves its own validation out of it), official test -> "test".
  label: 1 = fake (谣言), 0 = real (事实); posts without a loadable image are dropped.

python -m tools.prepare_weibo21 --mcfend /root/dl/mcfend/mcfend/news.csv --mdfend /root/dl/mdfend \
    --root data/weibo21
The .pkl files are read with an unpickler that only accepts the pandas/numpy classes of a DataFrame
(pandas is needed for that); {train,val,test}.jsonl next to them are used instead when present.
"""
from __future__ import annotations

import argparse
import ast
import csv
import html
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from coolantpp.data import write_manifest
from tools.common import readable

LABEL = {"谣言": 1, "事实": 0}
ALLOWED = {("pandas.core.frame", "DataFrame"), ("pandas.core.internals.managers", "BlockManager"),
           ("pandas.core.indexes.base", "_new_Index"), ("pandas.core.indexes.base", "Index"),
           ("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"),
           ("pandas.core.indexes.range", "RangeIndex"), ("builtins", "slice")}


def norm(text: str) -> str:
    return re.sub(r"\s+", "", html.unescape(text or ""))


def load_split(folder: str, name: str) -> list:
    path = os.path.join(folder, name + ".jsonl")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    import pickle

    from pandas.compat.pickle_compat import Unpickler

    class Safe(Unpickler):
        def find_class(self, module, cls):
            if (module, cls) not in ALLOWED:
                raise pickle.UnpicklingError(f"refusing {module}.{cls}")
            return super().find_class(module, cls)

    with open(os.path.join(folder, name + ".pkl"), "rb") as f:
        return Safe(f).load().to_dict("records")


def urls(field: str) -> list:
    try:
        value = ast.literal_eval(field)
    except (ValueError, SyntaxError):
        value = [field]
    out = []
    for u in value if isinstance(value, (list, tuple)) else [value]:
        u = html.unescape(str(u).strip())
        if u.startswith("//"):
            u = "https:" + u
        if u:
            out.append(u.replace("http://", "https://", 1))
    return out


def fetch(url: str, path: str, tries: int = 3) -> bool:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://weibo.com/"})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(request, timeout=30) as f:
                data = f.read()
            if len(data) < 1000:
                return False
            with open(path, "wb") as f:
                f.write(data)
            if readable(path):
                return True
            os.remove(path)
            return False
        except urllib.error.HTTPError as e:
            if e.code in (403, 404, 410):
                return False
        except Exception:
            pass
        time.sleep(2 * (attempt + 1))
    return False


def first_image(post_id: str, candidates: list, folder: str):
    for k, url in enumerate(candidates[:5]):
        ext = os.path.splitext(url.split("?")[0])[1].lower()
        ext = ext if ext in (".jpg", ".jpeg", ".png", ".gif", ".webp") else ".jpg"
        path = os.path.join(folder, f"{post_id}_{k}{ext}")
        if os.path.exists(path) and readable(path):
            return path
        if fetch(url, path):
            return path
    return None


def parse_time(value: str):
    for fmt in ("%Y/%m/%d %H:%M", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(value.strip(), fmt).timestamp()
        except ValueError:
            continue
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcfend", required=True, help="mcfend/news.csv")
    ap.add_argument("--mdfend", required=True, help="folder with MDFEND train/val/test .pkl (or .jsonl)")
    ap.add_argument("--root", default="data/weibo21")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    csv.field_size_limit(10 ** 9)
    with open(args.mcfend, encoding="utf-8-sig") as f:
        weibo = [r for r in csv.DictReader(f) if r["platform"] == "微博"]
    by_text = defaultdict(list)
    for r in weibo:
        by_text[norm(r["content"])].append(r)

    posts, seen, stats = [], {}, Counter()
    for name, split in (("train", "train"), ("val", "train"), ("test", "test")):
        for rec in load_split(args.mdfend, name):
            key = norm(rec["content"])
            matches = [m for m in by_text.get(key, []) if m["pic_url"].strip()]
            if not by_text.get(key):
                stats[f"{name} unmatched"] += 1
                continue
            if not matches:
                stats[f"{name} no image url"] += 1
                continue
            if any(LABEL.get(m["label"]) != int(rec["label"]) for m in matches):
                stats[f"{name} label disagreement"] += 1
                continue
            if key in seen:  # the same text twice: keep the first occurrence (official order: train, val, test)
                stats[f"{name} repeated text ({seen[key]} first)"] += 1
                continue
            seen[key] = name
            m = matches[0]
            posts.append({"id": m["news_id"], "text": rec["content"], "label": int(rec["label"]), "split": split,
                          "domain": rec.get("category"), "timestamp": parse_time(m["publish_time"]),
                          "urls": [u for c in matches for u in urls(c["pic_url"])]})

    folder = os.path.join(args.root, "images")
    os.makedirs(folder, exist_ok=True)
    with ThreadPoolExecutor(args.workers) as pool:
        found = list(pool.map(lambda p: first_image(p["id"], p["urls"], folder), posts))
    records = []
    for p, path in zip(posts, found):
        if path is None:
            stats[f"{p['split']} image not loadable"] += 1
            continue
        rec = {k: v for k, v in p.items() if k != "urls"}
        rec["image"] = os.path.relpath(path, args.root)
        records.append(rec)
    write_manifest(os.path.join(args.root, "manifest.jsonl"), records)
    for k in sorted(stats):
        print(f"  dropped, {k}: {stats[k]}")
    for split in ("train", "test"):
        c = Counter(r["label"] for r in records if r["split"] == split)
        print(f"  {split}: {sum(c.values())} posts, fake {c[1]}, real {c[0]}")


if __name__ == "__main__":
    main()
