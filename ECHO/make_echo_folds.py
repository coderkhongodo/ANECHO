"""Echo-disjoint development folds and the official manifest with echo groups, from the TRAINING posts only.

python make_echo_folds.py --manifest ../COOLANT++/data/weibo/manifest_full.jsonl
``event`` is set to the echo group, so val_by=event is echo-disjoint for every method. Groups larger than 10% of
the posts stay in training. The official test posts are copied unchanged into manifest_echo.jsonl only.
"""
import argparse

import numpy as np

import echofnd  # noqa: F401
from coolantpp.data import read_manifest, write_manifest
from echofnd.groups import echo_groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--threshold", type=float, default=0.4)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--ratio", type=float, default=0.2)
    ap.add_argument("--no-image", action="store_true")
    args = ap.parse_args()
    records = read_manifest(args.manifest)
    train = [r for r in records if r["split"] == "train"]
    c = echo_groups([r["text"] for r in train], [r["image"] for r in train], args.threshold,
                    use_image=not args.no_image)
    train = [{**r, "event": f"echo{g}"} for r, g in zip(train, c)]
    base = args.manifest.replace("_full.jsonl", "").replace(".jsonl", "")
    write_manifest(base + "_echo.jsonl", train + [r for r in records if r["split"] == "test"])
    size = np.bincount(c)
    y = np.array([r["label"] for r in train])
    order = np.random.default_rng(0).permutation(len(size))
    start = 0
    for k in range(args.folds):
        held, total = set(), 0
        while total < args.ratio * len(train) and start < len(order):
            g = int(order[start])
            start += 1
            if size[g] <= 0.1 * len(train):
                held.add(g)
                total += int(size[g])
        out = [{**r, "split": "test" if int(g) in held else "train"} for r, g in zip(train, c)]
        path = base + f"_echo_dev{k}.jsonl"
        write_manifest(path, out)
        m = np.isin(c, list(held))
        print(f"{path}: {len(held)} groups / {m.sum()} posts held out, {y[m].mean():.1%} fake")


if __name__ == "__main__":
    main()
