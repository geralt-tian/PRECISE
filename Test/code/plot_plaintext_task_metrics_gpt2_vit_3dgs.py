#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from approx_sensitivity_common import load_json


CONFIGS = ["P0", "shaft", "degree14"]
COLORS = {
    "P0": "#4E79A7",
    "shaft": "#59A14F",
    "degree14": "#E15759",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--summary-dir", type=Path, required=True)
    return parser.parse_args()


def plot_gpt2_vit_accuracy(rows, summary_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, task in zip(axes, ("GPT-2", "ViT")):
        task_rows = [row for row in rows if row["Task"] == task]
        values = [float(next(row for row in task_rows if row["Config"] == cfg)["Accuracy"]) for cfg in CONFIGS]
        ax.bar(CONFIGS, values, color=[COLORS[cfg] for cfg in CONFIGS])
        ax.set_title(task)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Accuracy")
        ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(summary_dir / "gpt2_vit_accuracy.png", dpi=160)
    plt.close(fig)


def plot_3dgs_quality(rows, summary_dir: Path) -> None:
    task_rows = [row for row in rows if row["Task"] == "3DGS"]
    psnr_vals = [float(next(row for row in task_rows if row["Config"] == cfg)["PSNR"]) for cfg in CONFIGS]
    ssim_vals = [float(next(row for row in task_rows if row["Config"] == cfg)["SSIM"]) for cfg in CONFIGS]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].bar(CONFIGS, psnr_vals, color=[COLORS[cfg] for cfg in CONFIGS])
    axes[0].set_title("3DGS PSNR")
    axes[0].set_ylabel("PSNR")
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(CONFIGS, ssim_vals, color=[COLORS[cfg] for cfg in CONFIGS])
    axes[1].set_title("3DGS SSIM")
    axes[1].set_ylabel("SSIM")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(summary_dir / "3dgs_quality.png", dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.summary_dir.mkdir(parents=True, exist_ok=True)
    payload = load_json(args.summary_json)
    rows = payload["rows"]
    plot_gpt2_vit_accuracy(rows, args.summary_dir)
    plot_3dgs_quality(rows, args.summary_dir)


if __name__ == "__main__":
    main()
