"""Shared by weibo/weibo.py and twitter/twitter.py.

The COOLANT baseline uses the same validation split, selection rule, seeds and metrics as
COOLANT++, all imported from the COOLANT++ folder, so that the two can be compared.
"""
import argparse
import json
import os
import statistics
import sys

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "COOLANT++"))

from coolantpp.config import build_config  # noqa: E402
from coolantpp.data import NewsDataset, holdout  # noqa: E402
from coolantpp.engine import pick_device, seed_everything, split_records  # noqa: E402
from coolantpp.metrics import classification_metrics  # noqa: E402

__all__ = ["BestEpoch", "NewsDataset", "base_parser", "build_config", "classification_metrics",
           "holdout", "pick_device", "run_seeds", "seed_everything", "soft_loss",
           "split_records", "unmatched_shift"]


def base_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", default="fixed", choices=("fixed", "released"),
                   help="released: the authors' algorithm as published on GitHub; fixed: text "
                        "branch trainable, no mixing across the batch, temperature as in the "
                        "paper, detection module kept in train mode")
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=10, help="0 disables early stopping")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--selection", default="val", choices=("val", "test", "last"),
                   help="test = what the original scripts did (optimistic)")
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--output-dir", required=True)
    return p


def soft_loss(logits, target):
    logprobs = logits.log_softmax(dim=1)
    return -(target * logprobs).sum() / logits.shape[0]


def unmatched_shift(n):
    """Offset used to pair a text with another post's image; 3 is a no-op when n == 3."""
    return 3 if n > 3 else 1


class BestEpoch:
    """Keeps the weights of the epoch with the best selection accuracy."""

    def __init__(self, modules, patience):
        self.modules, self.patience = modules, patience
        self.acc, self.epoch, self.state = -1.0, 0, None

    def update(self, epoch, acc):
        """Returns True when training should stop."""
        if acc > self.acc:
            self.acc, self.epoch = acc, epoch
            self.state = [{k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
                          for m in self.modules]
        return bool(self.patience) and epoch - self.epoch >= self.patience

    def restore(self):
        if self.state is not None:
            for module, state in zip(self.modules, self.state):
                module.load_state_dict(state)


def run_seeds(args, run_one):
    """run_one(args, seed) -> test metrics. Finished seeds are skipped on restart."""
    setup = {k: v for k, v in vars(args).items() if k not in ("seeds", "output_dir", "num_workers")}
    results = []
    for seed in args.seeds:
        out = os.path.join(args.output_dir, f"seed{seed}")
        path = os.path.join(out, "metrics.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                done = json.load(f)
            if done["setup"] != setup:
                raise SystemExit(f"{path} was produced with different options; "
                                 "use another --output-dir or delete it")
            results.append(done["test"])
            continue
        print(f"=== seed {seed}")
        seed_everything(seed)
        metrics = run_one(args, seed)
        os.makedirs(out, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"test": metrics, "setup": setup}, f, indent=2)
        results.append(metrics)
    summary = {}
    for key in results[0]:
        values = [r[key] for r in results]
        summary[key] = {"mean": statistics.mean(values), "n": len(values),
                        "std": statistics.stdev(values) if len(values) > 1 else None}
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    for key in ("accuracy", "macro_f1", "fake_f1", "real_f1"):
        row = summary[key]
        std = "n/a" if row["std"] is None else f"{row['std']:.4f}"
        print(f"{key}: {row['mean']:.4f} +- {std} (n={row['n']}, sample std)")
    return summary
