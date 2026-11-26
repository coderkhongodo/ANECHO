"""Final decision: anechoic evidence + a fine-tuned network, weighted on echo-disjoint validation posts.

python fuse.py --evidence outputs/official/weibo_val --net ../ECHO/outputs/official/plain_seed1 [--out dir]
Both folders hold test_predictions.npz with ids, label, logit, val_ids, val_label, val_logit.
"""
import argparse
import json
import os

import numpy as np

import anecho  # noqa: F401
from anecho.fusion import fuse

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", required=True)
    ap.add_argument("--net", required=True, nargs="+")
    ap.add_argument("--out")
    args = ap.parse_args()
    result, logit, ids, label = fuse(args.evidence, args.net)
    print(json.dumps({k: (v if isinstance(v, (list, dict)) else round(v, 4)) for k, v in result.items()}))
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        np.savez_compressed(os.path.join(args.out, "test_predictions.npz"), ids=ids, label=label, logit=logit)
        with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump({"test": result}, f, indent=2)
