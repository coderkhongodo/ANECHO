"""Run the paper's training configurations with local data and write fresh run logs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DATASETS = {"weibo-17": "weibo", "weibo-21": "weibo21", "twitter-2016": "twitter"}
BASELINES = ("eann", "spotfake", "mvae", "mcan", "cafe", "fndclip")
METHODS = ("anecho", "ablations", "baselines", "coolant", "coolantpp", "linear", "ensemble")
ABLATIONS = {
    "loo": ("groups=post",),
    "random": ("groups=random",),
    "fixed_additive": ("learn=false", "cross=false"),
    "no_products": ("cross=false",),
    "no_image": ("views=text,neutral,form,lexical",),
    "no_lexical": ("views=text,neutral,image,form",),
    "no_normalized_text": ("views=text,image,form,lexical",),
    "no_style": ("views=text,neutral,image,lexical",),
    "no_raw_text": ("views=neutral,image,form,lexical",),
    "only_text": ("views=text", "cross=false"),
    "only_image": ("views=image", "cross=false"),
    "only_lexical": ("views=lexical", "cross=false"),
}


def train(directory, destination, command, dry_run, log_name="train.log"):
    argv = [sys.executable, "-u", *(str(item) for item in command)]
    if dry_run:
        print(directory, subprocess.list2cmdline(argv))
        return
    destination.mkdir(parents=True, exist_ok=True)
    log = destination / log_name
    print(f"Running {destination.name} ({log})", flush=True)
    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "6")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    with log.open("w", encoding="utf-8") as file:
        subprocess.run(argv, cwd=ROOT / directory, env=env, stdout=file, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("method", choices=("all", *METHODS))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "reruns")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    key = DATASETS[args.dataset]
    twitter = key == "twitter"
    available = ("anecho", "ablations", "coolant", "coolantpp") if twitter else METHODS
    if args.method != "all" and args.method not in available:
        parser.error(f"{args.method} was not reported under this protocol for {args.dataset}")
    launch = available if args.method == "all" else (args.method,)
    filename = "manifest_2016.jsonl" if twitter else "manifest_echo.jsonl"
    manifest = (args.manifest or ROOT / "data" / key / filename).resolve()
    if not args.dry_run and not manifest.is_file():
        parser.error(f"Prepare the data first (see data/README.md): {manifest}")
    destination = args.out.resolve() / args.dataset
    encoder = "bert-base-uncased" if twitter else "bert-base-chinese"
    pp_config = "twitter.yaml" if twitter else "weibo.yaml"
    an_config = f"{key}.yaml"

    def run(directory, path, command, log_name="train.log"):
        train(directory, path, command, args.dry_run, log_name)

    anecho_variants = {"full": ()} if "anecho" in launch or "ensemble" in launch else {}
    if "ablations" in launch:
        anecho_variants.update(
            {"loo": ("groups=post",), "event": ("groups=event",)} if twitter else ABLATIONS
        )
    for variant, extra in anecho_variants.items():
        for holdout in range(3):
            if args.method == "ensemble" and holdout != 0:
                continue
            path = destination / "anecho" / variant / f"holdout{holdout}"
            run("ANECHO", path, [
                "train.py", "--config", f"configs/{an_config}", f"manifest={manifest}",
                "cross=true", "val_ratio=0.1", f"val_seed={holdout}", f"cap={10 if twitter else 0}",
                "seed=1", "steps=60", "lr=0.1", f"output_dir={path}", *extra,
            ])

    for seed in range(1, 4):
        if "baselines" in launch:
            for method in BASELINES:
                path = destination / method / f"seed{seed}"
                run("BASELINES", path, [
                    "train.py", "--manifest", manifest, "--text-encoder", encoder, "--model", method,
                    "--clip", "OFA-Sys/chinese-clip-vit-base-patch16", "--seed", seed,
                    "--epochs", 50, "--patience", 10, "--batch-size", 64, "--output-dir", path,
                ])
        if "coolant" in launch:
            path = destination / "coolant" / f"seed{seed}"
            run(".", path, [
                "weibo/weibo.py", "--manifest", manifest, "--bert", encoder, "--val-by", "event",
                "--variant", "fixed", "--seeds", seed, "--epochs", 50, "--patience", 10,
                "--num-workers", 6, "--output-dir", path,
            ])
        if "coolantpp" in launch or "ensemble" in launch:
            path = destination / "coolantpp" / f"seed{seed}"
            run("COOLANT++", path, [
                "train.py", "--config", f"configs/{pp_config}", f"manifest={manifest}",
                "val_by=event", "epochs=50", "patience=10", f"seed={seed}", "amp=true",
                "num_workers=6", f"output_dir={path}",
            ])
            run("ECHO", path, ["dump_coolantpp.py", path], "export.log")
        if "linear" in launch:
            path = destination / "linear" / f"seed{seed}"
            run("ECHO", path, [
                "train.py", "--config", "configs/weibo.yaml", f"manifest={manifest}",
                "epochs=50", "patience=10", "beta=0", f"seed={seed}", f"output_dir={path}",
            ])
        if "ensemble" in launch:
            path = destination / "ensemble" / f"seed{seed}"
            run("ANECHO", path, [
                "fuse.py", "--evidence", destination / "anecho/full/holdout0", "--net",
                destination / "coolantpp" / f"seed{seed}", "--out", path,
            ])


if __name__ == "__main__":
    main()
