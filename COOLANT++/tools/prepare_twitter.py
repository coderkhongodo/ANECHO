"""Twitter (MediaEval Verifying Multimedia Use) -> manifest.jsonl

Reads the tab-separated posts files of github.com/MKLab-ITI/image-verification-corpus, in
either the 2015 (tweetId, tweetText, imageId(s), ...) or 2016 (post_id, post_text, ...) naming.

python -m tools.prepare_twitter --root data/twitter \
    --train-posts mediaeval2015/devset/tweets.txt \
    --test-posts mediaeval2015/testset/tweets.txt \
    --image-dirs mediaeval2015/devset mediaeval2015/testset
"""
from __future__ import annotations

import argparse
import os
import re
from email.utils import parsedate_to_datetime

from coolantpp.data import write_manifest
from tools.common import first_readable, index_images, report

S1 = {"train": {1: 5007, 0: 6840}, "test": {1: 614, 0: 792}}
COLUMNS = {
    "id": ("post_id", "tweetId"),
    "text": ("post_text", "tweetText"),
    "image": ("image_id(s)", "image_id", "imageId(s)", "imageId"),
    "time": ("timestamp",),
    "label": ("label",),
}


def event_of(image_id: str) -> str:
    """sandyA_fake_46 -> sandy, eclipse_video_01 -> eclipse, attacks_paris_1 -> attacks_paris."""
    event = re.split(r"_(?:fake|real|video)(?:_|\d|$)", image_id, flags=re.IGNORECASE)[0]
    event = re.sub(r"_\d+$", "", event)
    return "sandy" if event in ("sandyA", "sandyB") else event  # merged in the 2016 release


def parse_time(value: str):
    try:  # "Mon Oct 29 22:34:00 +0000 2012" -> RFC 2822 order
        # a few rows read "03: 13: 40"
        _, month, day, clock, offset, year = re.sub(r":\s+", ":", value).split()
        return parsedate_to_datetime(f"{day} {month} {year} {clock} {offset}").timestamp()
    except (ValueError, TypeError):
        return None


def parse_posts(path: str):
    # Posts contain bare quotes, so this is split by hand instead of with csv.
    with open(path, encoding="utf-8", errors="replace", newline="") as f:
        lines = [line.rstrip("\r") for line in f.read().split("\n")]
    header = [h.strip() for h in lines[0].lstrip("﻿").split("\t")]
    col = {}
    for key, names in COLUMNS.items():
        found = [header.index(n) for n in names if n in header]
        if not found:
            raise SystemExit(f"{path}: none of the columns {names} in {header}")
        col[key] = found[0]
    for n, line in enumerate(lines[1:], 2):
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) != len(header):
            print(f"  {path}:{n}: {len(parts)} columns instead of {len(header)}, skipped")
            continue
        yield (parts[col["id"]].strip(), parts[col["text"]],
               [k.strip() for k in parts[col["image"]].split(",") if k.strip()],
               parse_time(parts[col["time"]].strip()), parts[col["label"]].strip().lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--train-posts", required=True, help="relative to --root")
    ap.add_argument("--test-posts", required=True, help="relative to --root")
    ap.add_argument("--image-dirs", nargs="+", required=True, help="relative to --root")
    ap.add_argument("--out", help="default: ROOT/manifest.jsonl")
    ap.add_argument("--humor", default="drop", choices=("drop", "fake"),
                    help="what to do with posts labelled 'humor' (2015 devset)")
    ap.add_argument("--keep-missing-image", action="store_true")
    ap.add_argument("--alias-posts", nargs="*", default=[],
                    help="posts files that list the same tweets under other image ids. The 2016 devset reuses "
                         "the 2015 tweets and images but renames the Sandy images: pass both 2015 tweets.txt")
    args = ap.parse_args()

    index = index_images([os.path.join(args.root, d) for d in args.image_dirs], args.root)
    labels = {"fake": 1, "real": 0}
    if args.humor == "fake":
        labels["humor"] = 1
    alias = {}
    for rel in args.alias_posts:
        for pid, _, keys, _, _ in parse_posts(os.path.join(args.root, rel)):
            alias[pid] = keys
    records, seen, skipped, no_image, duplicate = [], set(), 0, 0, 0
    for split, rel in (("train", args.train_posts), ("test", args.test_posts)):
        for pid, text, keys, ts, label in parse_posts(os.path.join(args.root, rel)):
            if label not in labels:
                skipped += 1
                continue
            if pid in seen:
                duplicate += 1
                continue
            image = first_readable(keys + alias.get(pid, []), index, args.root)
            if image is None:
                no_image += 1
                if not args.keep_missing_image:
                    continue
            seen.add(pid)
            # t.co links are unique per tweet: noise, and a shortcut for memorisation.
            text = re.sub(r"https?:\S+", " ", text).replace("\\n", " ")
            records.append({"id": pid, "text": re.sub(r"\s+", " ", text).strip(),
                            "label": labels[label], "split": split, "image": image,
                            "event": event_of(keys[0]) if keys else None, "timestamp": ts})
    out = args.out or os.path.join(args.root, "manifest.jsonl")
    write_manifest(out, records)
    report(out, records, S1)
    if not args.alias_posts:
        print("  note: S1 lists 5,007 fake / 6,840 real training posts, but the MediaEval 2015 "
              "devset has 6,840 fake / 5,008 real unique posts; S1 appears to have the classes swapped")
    print(f"  without readable image: {no_image} "
          f"({'kept' if args.keep_missing_image else 'dropped'}); other labels skipped: "
          f"{skipped}; duplicate ids dropped: {duplicate}; without timestamp: "
          f"{sum(r['timestamp'] is None for r in records)}")


if __name__ == "__main__":
    main()
