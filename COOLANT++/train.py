"""python train.py --config configs/weibo.yaml [key=value ...]"""
import argparse

from coolantpp.config import load_config
from coolantpp.engine import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*", help="key=value, see coolantpp/config.py")
    args = parser.parse_args()
    run(load_config(args.config, args.overrides))
