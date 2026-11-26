"""Evaluate a checkpoint, optionally on another dataset (Supplementary Table S14).

python evaluate.py --ckpt outputs/weibo/best.pt [--manifest other.jsonl] [--dump out.npz]
"""
import argparse
import json

import numpy as np
import torch
from transformers import AutoTokenizer

from coolantpp.config import build_config
from coolantpp.data import read_manifest
from coolantpp.engine import make_loader, pick_device, predict, summarize
from coolantpp.model import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--manifest", help="defaults to the manifest used for training")
    parser.add_argument("--image-root", help="defaults to the manifest's folder")
    parser.add_argument("--split", default="test", choices=("train", "test"))
    parser.add_argument("--dump", help="npz with ids, labels, logits, alphas, gates and r "
                                       "(for the t-SNE and gate figures)")
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = build_config(ckpt["config"])
    if args.manifest:
        cfg.manifest, cfg.image_root = args.manifest, None
    cfg.pretrained = False  # weights come from the checkpoint
    device = pick_device()
    model = build_model(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device)

    records = [r for r in read_manifest(cfg.manifest) if r["split"] == args.split]
    loader = make_loader(records, cfg, AutoTokenizer.from_pretrained(cfg.text_encoder),
                         shuffle=False, image_root=args.image_root)
    pred = predict(model, loader, device)
    print(json.dumps(summarize(pred), indent=2))
    if args.dump:
        arrays = {k: v.numpy() for k, v in pred.items() if k != "ids"}
        np.savez_compressed(args.dump, ids=np.array(pred["ids"]), **arrays)


if __name__ == "__main__":
    main()
