"""Run one re-implemented baseline under the shared protocol.

python train.py --manifest ../COOLANT++/data/weibo/manifest_echo.jsonl --text-encoder bert-base-chinese \
    --model cafe --seed 1 --output-dir outputs/weibo/cafe/seed1
FND-CLIP also needs --clip OFA-Sys/chinese-clip-vit-base-patch16 (Chinese) or openai/clip-vit-base-patch32.
"""
import argparse

import baselines  # noqa: F401
from baselines.engine import run
from baselines.models import NEEDS


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--text-encoder", required=True)
    ap.add_argument("--model", required=True, choices=sorted(NEEDS))
    ap.add_argument("--clip")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--events", type=int, default=30, help="EANN: number of text clusters used as events")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--output-dir", required=True)
    return ap.parse_args(argv)


if __name__ == "__main__":
    run(parse())
