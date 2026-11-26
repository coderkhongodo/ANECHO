"""Seeds x variants, aggregated as mean +- sample standard deviation.

python run_experiments.py --config configs/weibo.yaml --group main ablation
Finished runs (metrics.json present) are skipped, so an interrupted job can be restarted.
"""
import argparse
import json
import os
import statistics

from coolantpp.config import build_config, load_config

# How each paper variant is realised. Entries marked (*) are interpretations: the paper
# names the variant without defining it. See README.
GROUPS = {
    "main": {"full": {}},
    "ablation": {  # Tables 3 and S3
        "full": {},
        "wo_ca": {"concept_bank": "none", "lambda_ca": 0.0},  # (*)
        "wo_gcru": {"fusion": "concat"},  # (*) Eqs. (6)-(9) replaced by concatenation
        "wo_reg": {"lambda_reg": 0.0},
        "random_concepts": {"concept_bank": "random"},
    },
    "gate": {"full": {}, "uniform_gate": {"fusion": "mean"}},  # not in the paper
    "normalization": {"unit": {}, "none": {"normalize": "none"}},  # not in the paper
    "consistency": {"sym_kl": {}, "js": {"consistency": "js"},
                    "mse": {"consistency": "mse"}},  # Table S4
    "staged": {"joint": {}, "staged_frozen": {"mode": "staged_frozen"},
               "staged_finetune": {"mode": "staged_finetune"}},  # Table S5 (*)
    "loss_terms": {  # Table S6
        "full": {}, "wo_lcc": {"lambda_cc": 0.0}, "wo_lrf": {"lambda_rf": 0.0},
        "wo_lreg": {"lambda_reg": 0.0}, "only_lcls": {"lambda_ca": 0.0, "lambda_reg": 0.0}},
    "concepts": {f"K{k}": {"num_concepts": k}
                 for k in (16, 32, 48, 64, 96, 128, 256)},  # Table S7
    "temperature": {f"tau{t}": {"tau": t} for t in (0.01, 0.05, 0.07, 0.1, 0.2, 0.5)},  # S8
    "weights": {f"ca{c}_reg{g}": {"lambda_ca": c, "lambda_reg": g} for c, g in (
        (0.05, 0.1), (0.1, 0.1), (0.2, 0.1), (0.3, 0.1), (0.5, 0.1),
        (0.2, 0.05), (0.2, 0.2), (0.2, 0.3))},  # Table S9
    "encoders": {f"{v}": {"visual_encoder": v}
                 for v in ("resnet18", "resnet34", "resnet50", "resnet101", "vit_b_16")},  # S10
}
COLUMNS = ("accuracy", "macro_f1", "fake_f1", "real_f1")


def aggregate(values):
    sd = statistics.stdev(values) if len(values) > 1 else float("nan")
    return {"mean": statistics.mean(values), "std": sd, "n": len(values)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--group", nargs="+", default=["main"], choices=sorted(GROUPS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--set", nargs="*", default=[], help="key=value for every run")
    args = parser.parse_args()
    base = load_config(args.config, args.set)

    from coolantpp.engine import run  # deferred: --help should not need torch
    import dataclasses
    for group in args.group:
        summary = {}
        for variant, overrides in GROUPS[group].items():
            results = []
            for seed in args.seeds:
                out = os.path.join(base.output_dir, group, variant, f"seed{seed}")
                cfg = build_config({**dataclasses.asdict(base), **overrides,
                                    "seed": seed, "output_dir": out})
                path = os.path.join(out, "metrics.json")
                if os.path.exists(path):
                    with open(path, encoding="utf-8") as f:
                        done = json.load(f)
                    if done["config"] != dataclasses.asdict(cfg):
                        raise SystemExit(f"{path} was produced by a different config; "
                                         "use another output_dir or delete it")
                    results.append(done["test"])
                    continue
                print(f"=== {group}/{variant} seed {seed}")
                results.append(run(cfg)["test"])
            keys = [k for k in results[0] if all(k in r for r in results)]
            summary[variant] = {k: aggregate([r[k] for r in results]) for k in keys}

        root = os.path.join(base.output_dir, group)
        with open(os.path.join(root, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        lines = ["| variant | " + " | ".join(COLUMNS) + " |", "|---" * (len(COLUMNS) + 1) + "|"]
        for variant, row in summary.items():
            cells = [f"{row[c]['mean']:.4f} ± {row[c]['std']:.4f}" for c in COLUMNS]
            lines.append(f"| {variant} | " + " | ".join(cells) + " |")
        table = "\n".join(lines)
        with open(os.path.join(root, "summary.md"), "w", encoding="utf-8") as f:
            f.write(table + "\n")
        print(f"\n{group} (seeds {args.seeds}, sample std)\n{table}")


if __name__ == "__main__":
    main()
