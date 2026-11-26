"""COOLANT baseline on CAFE's pre-extracted Twitter features.

python twitter/twitter.py --data-dir twitter --output-dir outputs/coolant_twitter_npz

--data-dir holds {train,test}_{text,image}_with_label.npz from github.com/cyxanna/CAFE.
To compare with COOLANT++ on raw tweets use weibo/weibo.py with a Twitter manifest instead.
"""
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from baseline_utils import (BestEpoch, base_parser, classification_metrics, holdout, pick_device,
                            run_seeds, soft_loss, unmatched_shift)
from clip import CLIP
from dataset import FeatureDataset
from mymodel import DetectionModule, SimilarityModule


def parse_args(argv=None):
    p = base_parser()
    p.add_argument("--data-dir", required=True)
    return p.parse_args(argv)


def prepare_data(text, image, label):
    """Real posts with their own image (matched) and with another post's image (unmatched)."""
    nr_index = [i for i, l in enumerate(label) if l == 0]
    if len(nr_index) < 2:
        nr_index += torch.randint(len(label), (2,)).tolist()
    matched_image = image[nr_index]
    return (text[nr_index], matched_image,
            matched_image.roll(unmatched_shift(len(nr_index)), dims=0))


@torch.no_grad()
def evaluate(clip_module, detection_module, loader, device):
    clip_module.eval()
    detection_module.eval()
    y_true, y_pred = [], []
    for text, image, label in loader:
        text, image = text.to(device), image.to(device)
        image_aligned, text_aligned = clip_module(image, text)
        logits, _, _ = detection_module(text, image, text_aligned, image_aligned)
        y_pred.extend(logits.argmax(1).tolist())
        y_true.extend(label.tolist())
    return classification_metrics(y_true, y_pred)


def run_one(args, seed):
    device = pick_device()

    def feature_set(split):
        return FeatureDataset(*[os.path.join(args.data_dir, f"{split}_{kind}_with_label.npz")
                                for kind in ("text", "image")])

    train_set, test_set = feature_set("train"), feature_set("test")
    val_set = None
    if args.selection == "val":
        rows = [{"id": i, "label": int(l)} for i, l in enumerate(train_set.test_labels)]
        kept, held = holdout(rows, args.val_ratio, "random", seed=0)
        train_set, val_set = (Subset(train_set, [r["id"] for r in part]) for part in (kept, held))
    print(f"train={len(train_set)} val={len(val_set or [])} test={len(test_set)} on {device}")

    def loader(data, shuffle=False):
        return DataLoader(data, batch_size=args.batch_size, shuffle=shuffle,
                          num_workers=args.num_workers,
                          drop_last=shuffle and len(data) % args.batch_size == 1,  # BatchNorm
                          generator=torch.Generator().manual_seed(seed))

    train_loader, test_loader = loader(train_set, shuffle=True), loader(test_set)
    select_loader = {"val": lambda: loader(val_set), "test": lambda: test_loader,
                     "last": lambda: None}[args.selection]()

    similarity_module = SimilarityModule().to(device)
    detection_module = DetectionModule().to(device)
    clip_module = CLIP(64, variant=args.variant).to(device)

    loss_func_similarity = torch.nn.CosineEmbeddingLoss(margin=0.2)
    loss_func_ce = torch.nn.CrossEntropyLoss()
    loss_func_skl = torch.nn.KLDivLoss(reduction="batchmean")
    optim_similarity = torch.optim.Adam(similarity_module.parameters(), lr=1e-3)
    optim_clip = torch.optim.AdamW(clip_module.parameters(), lr=1e-3, weight_decay=5e-4)
    optim_detection = torch.optim.Adam(detection_module.parameters(), lr=1e-3)

    best = BestEpoch([clip_module, detection_module], args.patience)
    for epoch in range(1, args.epochs + 1):
        similarity_module.train()
        clip_module.train()
        # The original never returns to train mode after its first evaluation.
        detection_module.train(args.variant == "fixed" or epoch == 1)
        sums, correct, count = [0.0, 0.0, 0.0], 0, 0
        for text, image, label in tqdm(train_loader, leave=False):
            text, image, label = text.to(device), image.to(device), label.to(device)

            # ---  TASK1 Similarity (consistency learning)  ---
            fixed_text, matched, unmatched = prepare_data(text, image, label)
            text_m, image_m, _ = similarity_module(fixed_text, matched)
            text_u, image_u, _ = similarity_module(fixed_text, unmatched)
            target = torch.cat([torch.ones(len(text_m)), -torch.ones(len(text_u))]).to(device)
            loss_similarity = loss_func_similarity(torch.cat([text_m, text_u]),
                                                   torch.cat([image_m, image_u]), target)
            optim_similarity.zero_grad()
            loss_similarity.backward()
            optim_similarity.step()

            # ---  TASK1 CLIP (contrastive learning with soft targets)  ---
            with torch.no_grad():
                text_sim, image_sim, _ = similarity_module(text, image)
                if args.variant == "fixed":  # cosine, the quantity L_ITM trains
                    text_sim, image_sim = F.normalize(text_sim, dim=1), F.normalize(image_sim, dim=1)
                soft_label = image_sim @ text_sim.T * clip_module.scale()
            image_aligned, text_aligned = clip_module(image, text)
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
                image_aligned, text_aligned = clip_module(image, text)
            pred, attention_score, skl_score = detection_module(text, image, text_aligned,
                                                                image_aligned)
            loss = loss_func_ce(pred, label) + 0.5 * loss_func_skl(attention_score, skl_score)
            if not torch.isfinite(loss + loss_clip + loss_similarity):
                raise FloatingPointError(f"non-finite loss in epoch {epoch}")
            optim_detection.zero_grad()
            loss.backward()
            optim_detection.step()

            count += len(label)
            correct += (pred.argmax(1) == label).sum().item()
            for i, value in enumerate((loss_similarity, loss_clip, loss)):
                sums[i] += value.item() * len(label)

        line = "epoch {:02d} itm={:.4f} clip={:.4f} det={:.4f} train_acc={:.4f}".format(
            epoch, *[s / count for s in sums], correct / count)
        stop = False
        if select_loader is not None:
            acc = evaluate(clip_module, detection_module, select_loader, device)["accuracy"]
            stop = best.update(epoch, acc)
            line += f" | {args.selection}_acc={acc:.4f}"
        print(line, flush=True)
        if stop:
            print(f"early stop, best epoch {best.epoch}")
            break

    best.restore()
    metrics = evaluate(clip_module, detection_module, test_loader, device)
    print("test:", {k: round(v, 4) for k, v in metrics.items()})
    return metrics


if __name__ == "__main__":
    run_seeds(parse_args(), run_one)
