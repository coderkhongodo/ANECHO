# ANECHO

ANECHO learns a multimodal kernel ridge classifier by withholding groups of near-duplicate posts together. It builds a label-free echo graph from text similarities and shared image references and computes group-deleted scores with a differentiable block solver. The paper compares it with independently rerun detectors on Weibo-17 and the image-recovered Weibo-21 cohort.

The [Reproducibility Supplement](ANECHO-Reproducibility-Supplement.pdf) gives the model settings, shared protocol, split counts, runtime measurement scopes and computing environment.

## Repository contents

- [ANECHO/](ANECHO/) contains the proposed model, training and fusion entry points, and YAML configurations.
- [BASELINES/](BASELINES/) contains EANN, SpotFake, MVAE, MCAN, CAFE and FND-CLIP. [COOLANT++/](COOLANT%2B%2B/), [weibo/](weibo/) and [ECHO/](ECHO/) contain the COOLANT++, COOLANT and linear-reference reruns and their supporting code.
- [data/](data/README.md) documents how to recover the original inputs and includes exact cohort IDs, archived split assignments, echo subsets and the relative references of the selected images.
- [Results](ANECHO/RESULTS.md), [run logs](runs/logs/) and [diagnostics](runs/diagnostics/) accompany the per-run metrics, predictions and logs in each model's `outputs/` directory. The corrected COOLANT runs are under [outputs/coolant/](outputs/coolant/). Six small ANECHO Weibo checkpoints and their corresponding predictions are under [ANECHO/outputs_repro/](ANECHO/outputs_repro/).

## Run experiments

Use a Python environment with PyTorch and torchvision builds for the accelerator you intend to use. The reported system used Python 3.12.16 and CUDA 13.2. A snapshot of the reported package versions is in [requirements-reported.txt](requirements-reported.txt). With PyTorch and torchvision installed, install the model and preparation dependencies.

```bash
python -m pip install transformers tokenizers huggingface-hub safetensors numpy scipy scikit-learn pillow pyyaml tqdm pandas
```

The code obtains BERT, Chinese CLIP (FND-CLIP) and ImageNet weights through the corresponding model libraries. See the supplement for model identifiers and reported software versions. Prepare the datasets using [data/README.md](data/README.md), then run from the repository root.

```bash
python runs/reproduce.py weibo-17 anecho
python runs/reproduce.py weibo-21 all
python runs/reproduce.py weibo-17 all --dry-run
```

Select `ablations`, `baselines`, `coolant`, `coolantpp`, `linear` or `ensemble` to run an individual experiment group. `all` includes ANECHO and its ablations, the comparators, and the optional ensemble. New runs go to `reruns/` with a separate log in each run directory.

## Check the archived results

From the repository root, the table check uses NumPy, SciPy and scikit-learn and runs on CPU using the included per-run predictions and metrics.

```bash
python runs/scripts/verify_tables.py
python runs/scripts/recompute_timings.py --out reruns/timings
```

The timing script reads the included logs and metrics to reproduce the archived timings. With the Weibo input assets in place and the ANECHO runs executed at least once to generate their frozen-feature caches, the following commands validate the harmonized audit and reproduce the kernel diagnostics from the included checkpoints.

```bash
python runs/scripts/verify_echo_audit.py
python runs/scripts/recompute_kernel_diagnostics.py --out reruns/kernels
```

The MediaEval 2016 files and run support the paper's exploratory Twitter comparison. Its inputs are described in [data/README.md](data/README.md).
