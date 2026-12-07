# PRECISE

Code for **PRECISE: Efficient Secure Transformer Inference via High-Degree Polynomial Evaluation and Fast-Converging Softmax**.

PRECISE implements two-party dealer-assisted ($(2+1)$-PC) secure Transformer inference over $\mathbb{Z}_{2^{64}}$ (Q16 fixed-point) built on top of the CrypTen/SHAFT runtime:

- **Masked Block Decomposition** for high-degree activations: degree-16 GELU, degree-17 Sigmoid, and degree-17 Tanh, each using 4 masked openings ($8l = 512$ online bits in 4 rounds) and a 13-bit interval guard.
- **RK2-based Secure Softmax**: second-order integration of the clipped Softmax ODE on $[-4, 12]$ with $N=8$ iterations (40 online rounds).
- **Dealer-assisted Comparison & ReLU**: 4-bit chunk tree comparison instantiated with dealer-assisted $1$-out-of-$16$ OT and Boolean AND.

## Setup

Activate your Python environment (PyTorch with CUDA recommended), then install the dependencies and prepare public datasets:

```bash
pip install -r requirements.txt
bash scripts/download_data.sh
# Optional: prefetch public HuggingFace BERT, GPT-2, and ViT checkpoints.
# bash scripts/download_data.sh --with-models
```

Model checkpoints and runtime caches are not committed to the repository. LAN/WAN emulation scripts use Linux `tc` (`netem`/`htb`) on `lo` (LAN: 1 Gbps, 0.8 ms RTT; WAN: 100 Mbps, 80 ms RTT).

## Reproducing Paper Experiments

Run all wrappers from the repository root:

| Wrapper | Paper Evaluation | Protocols / Benchmarks |
| --- | --- | --- |
| `experiments/run/01_gelu_error.sh` | Sec. VI-B / App. B | Joint 2PC validation of degree-16 GELU and degree-17 Sigmoid/Tanh masked kernels (error, communication, rounds) |
| `experiments/run/02_softmax_error.sh` | Sec. V-B (Fig. 3) | Real-arithmetic Euler vs. RK2 Softmax discretization error curves on $[-4, 12]^{768}$ |
| `experiments/run/03_operator_overhead.sh` | Sec. VI-A, VI-B, VI-D (Tables II, III, V) | Online runtime (LAN/WAN), communication, and rounds for ReLU, complete GELU/Sigmoid/Tanh, and Softmax |
| `experiments/run/04_task_overhead.sh` | Sec. VI-E (Table VI) | End-to-end BERT-base, GPT-2, and ViT-base inference comparing CrypTen+BOLT, SHAFT, and PRECISE (degree-16 GELU + RK2 Softmax) |
| `experiments/run/05_task_accuracy.sh` | Sec. VI-E (Table VII) | BERT GLUE (SST-2, QNLI, RTE, CoLA) accuracy and GPT-2 WikiText-103 perplexity for Plaintext, SHAFT ($N=32$), and PRECISE (degree-16 GELU, RK2 $N=8$) |

Examples:

```bash
# Quick 2PC validation of the degree-16 GELU and degree-17 Sigmoid/Tanh kernels
bash experiments/run/01_gelu_error.sh

# Operator benchmarks (set REPEATS=1 for a faster smoke run)
REPEATS=1 bash experiments/run/03_operator_overhead.sh

# End-to-end Transformer inference (BERT, GPT-2, ViT)
REPEATS=1 bash experiments/run/04_task_overhead.sh

# Task quality on GLUE (BERT) and WikiText-103 (GPT-2)
bash experiments/run/05_task_accuracy.sh
```

## Repository Layout

- `PRECISE/Test/code_degree16_kernel/`: Four-opening masked block implementations and validation/benchmark scripts for degree-16 GELU (`degree16_masked_runtime_patch.py`), degree-17 Sigmoid (`sigmoid17_masked_runtime_patch.py`), and degree-17 Tanh (`tanh17_masked_runtime_patch.py`).
- `PRECISE/Test/code_degree_eval/`: Complete GELU protocol benchmarks comparing BOLT+, SHAFT (Fourier), and PRECISE degree-16 (`benchmark_gelu_degree_protocols.py`).
- `PRECISE/Test/code_multitask_e2e/`: End-to-end private inference runners for BERT-base, GPT-2, and ViT-base (`run_private_bert_task_multitask.py`, `run_private_gpt2_task.py`, `run_private_vit_task.py`, `run_e2e_multitask_single_case.sh`).
- `PRECISE/Test/code/`: Softmax operator benchmarks (`benchmark_softmax_compare_bitwidth.py`) and BERT/GPT-2 task-quality evaluators (`plaintext_approx_runtime.py`, `run_plaintext_bert_task.py`, `run_plaintext_gpt2_wikitext_task.py`).
- `SHAFT/`: Underlying CrypTen/SHAFT 2PC runtime, dealer-assisted comparison/ReLU, and RK2 Softmax integration.
- `experiments/run/`: Top-level reproduction wrappers matching the evaluation tables and figures.
- `scripts/download_data.sh`: Downloads public WikiText-103 data caches and optional HuggingFace model checkpoints.
