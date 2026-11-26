"""python train.py --config configs/weibo.yaml [key=value ...]"""
import argparse

from echofnd.config import load_config
from echofnd.engine import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    run(load_config(args.config, args.overrides), log=lambda s: print(s, flush=True))
