"""COOLANT baseline on raw image-text posts (BERT + ResNet-18).

python weibo/weibo.py --manifest "COOLANT++/data/weibo/manifest.jsonl" --output-dir outputs/coolant_weibo

The manifest comes from COOLANT++/tools/prepare_{weibo,twitter}.py, so the same script also
runs COOLANT on Twitter under the same conditions (add --bert bert-base-uncased).
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from baseline_utils import (BestEpoch, NewsDataset, base_parser, build_config,
                            classification_metrics, pick_device, run_seeds, soft_loss,
                            split_records, unmatched_shift)
from clip import CLIP
from mymodel import Multi_Model, SimilarityModule


def parse_args(argv=None):
    p = base_parser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--bert", default="bert-base-chinese", help="name or local folder")
    p.add_argument("--max-tokens", type=int, default=200,
                   help="fixed length: the text CNN max-pools over padding, so padding to the "
                        "longest post of the batch would make predictions depend on the batch")
    p.add_argument("--val-by", default="random", choices=("random", "event", "time"))
    p.add_argument("--resnet-weights", default="IMAGENET1K_V1", help="'none' = random init")
    args = p.parse_args(argv)
    if args.resnet_weights.lower() == "none":
        args.resnet_weights = None
    return args


class Collate:
    def __init__(self, tokenizer, max_tokens):
        self.tokenizer, self.max_tokens = tokenizer, max_tokens

    def __call__(self, items):
        enc = self.tokenizer([it["text"] for it in items], padding="max_length", truncation=True,
                             max_length=self.max_tokens, return_tensors="pt")
        ids, mask = enc["input_ids"], enc["attention_mask"]
        types = enc.get("token_type_ids", torch.zeros_like(ids))
        return (ids, mask, types, torch.stack([it["image"] for it in items]),
                torch.tensor([it["label"] for it in items], dtype=torch.long))


def prepare_data(text, image, label):
    """Real posts with their own image (matched) and with another post's image (unmatched)."""
    nr_index = [i for i, l in enumerate(label) if l == 0]
    if len(nr_index) < 2:
        nr_index += torch.randint(len(label), (2,)).tolist()
    fixed_text = [t[nr_index] for t in text]
    matched_image = image[nr_index]
    return fixed_text, matched_image, matched_image.roll(unmatched_shift(len(nr_index)), dims=0)


@torch.no_grad()
def evaluate(clip_module, multi_model, loader, device, scores=None):
    clip_module.eval()
    multi_model.eval()
    y_true, y_pred = [], []
    for batch in loader:
        *text, image, label = [t.to(device) for t in batch]
        image_aligned, text_aligned = clip_module(*text, image)
        logits, _, _ = multi_model(*text, image, text_aligned, image_aligned)
        y_pred.extend(logits.argmax(1).tolist())
        y_true.extend(label.tolist())
        if scores is not None:  # fake-minus-real logit, for AUROC and paired comparisons
            scores.extend((logits[:, 1] - logits[:, 0]).float().tolist())
    return classification_metrics(y_true, y_pred)


def run_one(args, seed):
    device = pick_device()
    cfg = build_config({"manifest": args.manifest, "selection": args.selection,
                        "val_ratio": args.val_ratio, "val_by": args.val_by})
    train, val, test = split_records(cfg)
    print(f"train={len(train)} val={len(val or [])} test={len(test)} on {device}")
    collate = Collate(AutoTokenizer.from_pretrained(args.bert), args.max_tokens)
    root = os.path.dirname(os.path.abspath(args.manifest))

    def loader(records, shuffle=False):
        return DataLoader(NewsDataset(records, root, 224), batch_size=args.batch_size,
                          shuffle=shuffle, num_workers=args.num_workers, collate_fn=collate,
                          drop_last=shuffle and len(records) % args.batch_size == 1,  # BatchNorm
                          generator=torch.Generator().manual_seed(seed))

    train_loader, test_loader = loader(train, shuffle=True), loader(test)
    select_loader = {"val": lambda: loader(val), "test": lambda: test_loader,
                     "last": lambda: None}[args.selection]()

    similarity_module = SimilarityModule(args.bert, resnet_weights=args.resnet_weights).to(device)
    clip_module = CLIP(64, args.bert, variant=args.variant,
                       resnet_weights=args.resnet_weights).to(device)
    multi_model = Multi_Model(args.bert).to(device)

    loss_func_similarity = torch.nn.CosineEmbeddingLoss(margin=0.2)
    loss_func_ce = torch.nn.CrossEntropyLoss()
    loss_func_skl = torch.nn.KLDivLoss(reduction="batchmean")
    optim_similarity = torch.optim.Adam(similarity_module.parameters(), lr=1e-3, weight_decay=1e-5)
    optim_clip = torch.optim.AdamW(clip_module.parameters(), lr=1e-3, weight_decay=5e-4)
    # eps=1e-6 is the default of transformers.AdamW, which the original script used.
    optim_detection = torch.optim.AdamW(multi_model.parameters(), lr=2e-5, weight_decay=1e-4,
                                        eps=1e-6)
    scheduler = get_cosine_schedule_with_warmup(
        optim_detection, num_warmup_steps=len(train_loader),
        num_training_steps=args.epochs * len(train_loader))

    best = BestEpoch([clip_module, multi_model], args.patience)
    for epoch in range(1, args.epochs + 1):
        for module in (similarity_module, clip_module, multi_model):
            module.train()
        sums, correct, count = [0.0, 0.0, 0.0], 0, 0
        for batch in tqdm(train_loader, leave=False):
            *text, image, label = [t.to(device) for t in batch]

            # ---  TASK1 Similarity (consistency learning)  ---
            fixed_text, matched, unmatched = prepare_data(text, image, label)
            text_m, image_m, _ = similarity_module(*fixed_text, matched)
            text_u, image_u, _ = similarity_module(*fixed_text, unmatched)
            target = torch.cat([torch.ones(len(text_m)), -torch.ones(len(text_u))]).to(device)
            loss_similarity = loss_func_similarity(torch.cat([text_m, text_u]),
                                                   torch.cat([image_m, image_u]), target)
            optim_similarity.zero_grad()
            loss_similarity.backward()
            optim_similarity.step()

            # ---  TASK1 CLIP (contrastive learning with soft targets)  ---
            with torch.no_grad():
                text_sim, image_sim, _ = similarity_module(*text, image)
                if args.variant == "fixed":  # cosine, the quantity L_ITM trains
                    text_sim, image_sim = F.normalize(text_sim, dim=1), F.normalize(image_sim, dim=1)
                soft_label = image_sim @ text_sim.T * clip_module.scale()
            image_aligned, text_aligned = clip_module(*text, image)
            logits = image_aligned @ text_aligned.T * clip_module.scale()
            index = torch.arange(len(label), device=device)
            loss_hard = (loss_func_ce(logits, index) + loss_func_ce(logits.T, index)) / 2
            loss_soft = (soft_loss(logits, F.softmax(soft_label, 1))
                         + soft_loss(logits.T, F.softmax(soft_label.T, 1))) / 2
            loss_clip = loss_hard + 0.2 * loss_soft
            optim_clip.zero_grad()
            loss_clip.backward()
            optim_clip.step()

            # ---  TASK2 Detection  ---
            with torch.no_grad():  # the original discards this gradient before using it
                image_aligned, text_aligned = clip_module(*text, image)
            pred, attention_score, skl_score = multi_model(*text, image, text_aligned,
                                                           image_aligned)
            loss = loss_func_ce(pred, label) + 0.5 * loss_func_skl(attention_score, skl_score)
            if not torch.isfinite(loss + loss_clip + loss_similarity):
                raise FloatingPointError(f"non-finite loss in epoch {epoch}")
            optim_detection.zero_grad()
            loss.backward()
            optim_detection.step()
            scheduler.step()

            count += len(label)
            correct += (pred.argmax(1) == label).sum().item()
            for i, value in enumerate((loss_similarity, loss_clip, loss)):
                sums[i] += value.item() * len(label)

        line = "epoch {:02d} itm={:.4f} clip={:.4f} det={:.4f} train_acc={:.4f}".format(
            epoch, *[s / count for s in sums], correct / count)
        stop = False
        if select_loader is not None:
            acc = evaluate(clip_module, multi_model, select_loader, device)["accuracy"]
            stop = best.update(epoch, acc)
            line += f" | {args.selection}_acc={acc:.4f}"
        print(line, flush=True)
        if stop:
            print(f"early stop, best epoch {best.epoch}")
            break

    best.restore()
    scores = []
    metrics = evaluate(clip_module, multi_model, test_loader, device, scores)
    print("test:", {k: round(v, 4) for k, v in metrics.items()})
    out = os.path.join(args.output_dir, f"seed{seed}")
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "test_predictions.npz"), ids=np.array([r["id"] for r in test]),
                        logit=np.array(scores), label=np.array([r["label"] for r in test]))
    return metrics


if __name__ == "__main__":
    run_seeds(parse_args(), run_one)
