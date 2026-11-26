"""Re-split a manifest (Supplementary Table S15): random, event-disjoint or chronological.

python -m tools.make_split --manifest data/weibo/manifest.jsonl --by event \
    --out data/weibo/manifest_event.jsonl
Keep --out in the same folder as the source so that image paths stay valid.
"""
from __future__ import annotations

import argparse

from coolantpp.data import holdout, read_manifest, write_manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--by", required=True, choices=("random", "event", "time"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--test-ratio", type=float, help="default: same share as the source manifest")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    records = read_manifest(args.manifest)
    ratio = args.test_ratio
    if ratio is None:
        ratio = sum(r["split"] == "test" for r in records) / len(records)
    train, test = holdout(records, ratio, args.by, args.seed)
    out = [{**r, "split": "train"} for r in train] + [{**r, "split": "test"} for r in test]
    write_manifest(args.out, out)
    for name, part in (("train", train), ("test", test)):
        fake = sum(r["label"] for r in part) / len(part)
        print(f"{name}: {len(part)} posts, {fake:.1%} fake")
        if not 0.2 <= fake <= 0.8:
            print(f"  WARNING: {name} is dominated by one class; accuracy alone is misleading here")


if __name__ == "__main__":
    main()
