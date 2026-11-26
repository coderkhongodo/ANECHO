"""Weibo (Jin et al. / EANN release) -> manifest.jsonl

Expected layout under --root (as in github.com/yaqingwang/EANN-KDD18, data/weibo):
  tweets/{train,test}_{rumor,nonrumor}.txt   three lines per post: 15 metadata fields,
                                             image urls, text (possibly empty); CRLF
  rumor_images/  nonrumor_images/
  {train,validate,test}_id.pickle            optional, EANN's post id -> event id

python -m tools.prepare_weibo --root data/weibo [--event-pickles data/weibo/*_id.pickle]
"""
from __future__ import annotations

import argparse
import os
import pickle
import re
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np

from coolantpp.data import write_manifest
from tools.common import first_readable, index_images, report

S1 = {"train": {1: 3749, 0: 3783}, "test": {1: 1000, 0: 996}}
FILES = (("train", 1, "train_rumor"), ("train", 0, "train_nonrumor"),
         ("test", 1, "test_rumor"), ("test", 0, "test_nonrumor"))
CHINA = timezone(timedelta(hours=8))


def parse_time(value: str) -> Optional[float]:
    """Rumors store "2013-07-05 12:20" (China time), non-rumors epoch milliseconds."""
    value = value.strip()
    if re.fullmatch(r"\d{13}", value):
        return int(value) / 1000
    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M").replace(tzinfo=CHINA).timestamp()
    except ValueError:
        return None


def parse_file(path: str):
    # newline="" and split("\n"): universal newlines / splitlines() would also break lines at
    # a lone \r or at U+2028 inside a post and shift the three-line grouping.
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        lines = [line.rstrip("\r") for line in f.read().split("\n")]
    if lines and lines[-1] == "":
        lines.pop()
    if len(lines) % 3 == 2:
        lines.append("")  # the text of the last post is empty
    while len(lines) % 3 and lines and not lines[-1].strip():
        lines.pop()
    if len(lines) % 3:
        raise SystemExit(f"{path}: {len(lines)} lines is not a multiple of 3")
    for i in range(0, len(lines), 3):
        meta = lines[i].split("|")
        if len(meta) < 5 or not meta[0].strip().isdigit():
            raise SystemExit(f"{path}:{i + 1}: expected post metadata, got {lines[i][:80]!r}")
        keys = [os.path.splitext(u.strip().split("/")[-1])[0] for u in lines[i + 1].split("|")
                if u.strip() and u.strip().lower() != "null"]
        yield meta[0].strip(), parse_time(meta[4]), keys, lines[i + 2].strip()


class _EventUnpickler(pickle.Unpickler):
    """EANN's pickles are plain dicts of numpy integers; refuse to load anything else."""

    def find_class(self, module, name):
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name == "scalar":
            return np.int64(0).__reduce__()[0]
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def load_events(paths) -> dict:
    events = {}
    for path in paths:
        with open(path, "rb") as f:
            for pid, event in _EventUnpickler(f, encoding="latin1").load().items():
                events[str(pid)] = str(int(event))
    return events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", help="default: ROOT/manifest.jsonl")
    ap.add_argument("--event-pickles", nargs="+", default=[],
                    help="EANN's *_id.pickle; needed only for event-disjoint splits")
    ap.add_argument("--keep-missing-image", action="store_true",
                    help="keep posts without a readable image (fed as a flat image)")
    args = ap.parse_args()

    events = load_events(args.event_pickles)
    index = index_images([os.path.join(args.root, d) for d in ("rumor_images", "nonrumor_images")],
                         args.root)
    records, seen, no_image, duplicate, no_text = [], set(), 0, 0, 0
    for split, label, name in FILES:
        for pid, ts, keys, text in parse_file(os.path.join(args.root, "tweets", name + ".txt")):
            if pid in seen:
                duplicate += 1
                continue
            image = first_readable(keys, index, args.root)
            if image is None:
                no_image += 1
                if not args.keep_missing_image:
                    continue
            no_text += not text
            seen.add(pid)
            records.append({"id": pid, "text": text, "label": label, "split": split,
                            "image": image, "event": events.get(pid), "timestamp": ts})
    out = args.out or os.path.join(args.root, "manifest.jsonl")
    write_manifest(out, records)
    report(out, records, S1)
    print(f"  without readable image: {no_image} "
          f"({'kept' if args.keep_missing_image else 'dropped'}); duplicate ids dropped: "
          f"{duplicate}; empty text: {no_text}; without timestamp: "
          f"{sum(r['timestamp'] is None for r in records)}; without event: "
          f"{sum(r['event'] is None for r in records)}")


if __name__ == "__main__":
    main()
