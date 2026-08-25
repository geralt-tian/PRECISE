# PRECISE Artifact

This repository contains the code needed to reproduce the required experiment data for the anonymous artifact. Historical experiment directories are kept as implementation details; reviewers should use the unified entry scripts below.

## Setup

Activate or prepare your preferred Python environment first. The artifact scripts only run experiments after the required packages are available.

```bash
pip install -r requirements.txt
bash scripts/download_data.sh
# Optional: also prefetch public HuggingFace model checkpoints.
# bash scripts/download_data.sh --with-models
```

Datasets and model checkpoints are intentionally not committed except for the small FastAvatar 3D avatar sample inputs. Runtime caches and outputs are ignored by git.

## Required Experiment Entries

Run all commands from the repository root, or call the wrappers directly from any directory. Generated output filenames may keep historical experiment names; use the table below to match outputs to the required data.

| Wrapper | Required data |
| --- | --- |
| `experiments/run/01_gelu_error.sh` | GELU approximation-error data and plots |
| `experiments/run/02_softmax_error.sh` | Softmax Euler/Heun approximation-error data and plots |
| `experiments/run/03_operator_overhead.sh` | ReLU, GELU, and Softmax overhead tests |
| `experiments/run/04_task_overhead.sh` | BERT, GPT-2, ViT, and 3D avatar overhead tests |
| `experiments/run/05_task_accuracy.sh` | BERT, GPT-2, and 3D avatar accuracy/quality tests |

Examples:

```bash
bash experiments/run/01_gelu_error.sh
REPEATS=1 bash experiments/run/03_operator_overhead.sh
RESULT_ROOT=PRECISE/Test/results/task-accuracy bash experiments/run/05_task_accuracy.sh
```

## Repository Layout

- `FastAvatar/`: FastAvatar code and small 3D avatar sample inputs required by the 3D avatar scripts.
- `SHAFT/`: SHAFT runtime, operator protocols, benchmarks, tests, and example entrypoints, excluding models and generated results.
- `PRECISE/`: PRECISE 3D avatar secure inference entrypoints plus required experiment scripts, manifests, and summarization helpers under `PRECISE/Test/`.
- `PRECISE/Test/code_degree16_kernel/`: four-opening masked kernels and validation scripts for degree-16 GELU, degree-17 Sigmoid, and degree-17 Tanh.
- `experiments/run/`: reviewer-facing wrappers for the required experiment data.
- `scripts/download_data.sh`: prepares public LAMBADA and WikiText-103 caches used by GPT-2 accuracy tests.
