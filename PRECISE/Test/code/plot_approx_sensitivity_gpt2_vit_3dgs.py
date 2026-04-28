#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from approx_sensitivity_common import load_json


TASKS = ["gpt2_len128", "vit_base224", "3dgs"]
CONFIGS = ["shaft", "degree14"]
TASK_DISPLAY = {
    "gpt2_len128": "GPT-2",
    "vit_base224": "ViT",
    "3dgs": "3DGS",
}
CONFIG_COLORS = {
    "shaft": "#4E79A7",
    "degree14": "#E15759",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result_root", type=Path, required=True)
    parser.add_argument("--summary_dir", type=Path, required=True)
    return parser.parse_args()


def plot_operator_vs_task_deg(result_root: Path, summary_dir: Path) -> None:
    plt.figure(figsize=(7, 5))
    for task in TASKS:
        for config in CONFIGS:
            payload = load_json(result_root / "runs" / task / config / "result.json")
            x = float(payload["operator_error"])
            y = float(payload["task_deg"])
            plt.scatter(x, y, color=CONFIG_COLORS[config], s=70)
            plt.annotate(f"{TASK_DISPLAY[task]}-{config}", (x, y), fontsize=8, xytext=(4, 4), textcoords="offset points")
    plt.xlabel("operator_error")
    plt.ylabel("task_deg")
    plt.title("Operator Error vs Task Degradation")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(summary_dir / "operator_vs_task_deg.png", dpi=160)
    plt.close()


def plot_sensitivity_by_task(summary_json: Path, summary_dir: Path) -> None:
    payload = load_json(summary_json)
    values = [float(payload["sensitivity_by_task"][task]) for task in TASKS]
    labels = [TASK_DISPLAY[task] for task in TASKS]
    plt.figure(figsize=(6, 4))
    plt.bar(labels, values, color=["#4E79A7", "#59A14F", "#E15759"])
    plt.ylabel("mean sensitivity")
    plt.title("Mean Sensitivity By Task")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(summary_dir / "sensitivity_by_task.png", dpi=160)
    plt.close()


def plot_task_deg_by_task(summary_json: Path, summary_dir: Path) -> None:
    payload = load_json(summary_json)
    x = list(range(len(TASKS)))
    width = 0.35
    shaft_vals = [float(payload["task_deg_by_task"][task]["shaft"]) for task in TASKS]
    degree14_vals = [float(payload["task_deg_by_task"][task]["degree14"]) for task in TASKS]

    plt.figure(figsize=(7, 4))
    plt.bar([idx - width / 2 for idx in x], shaft_vals, width=width, color=CONFIG_COLORS["shaft"], label="shaft")
    plt.bar([idx + width / 2 for idx in x], degree14_vals, width=width, color=CONFIG_COLORS["degree14"], label="degree14")
    plt.xticks(x, [TASK_DISPLAY[task] for task in TASKS])
    plt.ylabel("task_deg")
    plt.title("Task Degradation By Task")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(summary_dir / "task_deg_by_task.png", dpi=160)
    plt.close()


def main() -> None:
    args = parse_args()
    args.summary_dir.mkdir(parents=True, exist_ok=True)
    plot_operator_vs_task_deg(args.result_root, args.summary_dir)
    plot_sensitivity_by_task(args.summary_dir / "summary.json", args.summary_dir)
    plot_task_deg_by_task(args.summary_dir / "summary.json", args.summary_dir)


if __name__ == "__main__":
    main()
