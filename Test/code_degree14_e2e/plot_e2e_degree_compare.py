#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.unicode_minus": False,
        "mathtext.fontset": "stix",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 10,
        "axes.linewidth": 1.0,
        "axes.edgecolor": "#333333",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)

STACK_COLORS = {
    "relu": "#4A8B7C",
    "gelu": "#7DBBA8",
    "softmax": "#F9E098",
    "others": "#EC9260",
}
BAR_COLORS = {
    "CrypTen+BOLT": "#ED7D31",
    "SHAFT": "#70AD47",
    "degree-8 (ours)": "#4472C4",
    "degree-14 (ours)": "#2A6F97",
}
HATCHES = {
    "CrypTen+BOLT": "///",
    "SHAFT": "...",
    "degree-8 (ours)": "",
    "degree-14 (ours)": "\\\\\\",
}


def _load(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def plot_e2e_breakdown(figure_data: dict, output_dir: Path) -> None:
    for network in ("LAN", "WAN"):
        rows = figure_data["e2e"][network]
        methods = [row["method"] for row in rows]
        relu = np.array([row["relu"] for row in rows])
        gelu = np.array([row["gelu"] for row in rows])
        softmax = np.array([row["softmax"] for row in rows])
        others = np.array([row["others"] for row in rows])
        totals = np.array([row["total"] for row in rows])

        fig, ax = plt.subplots(figsize=(10.8, 4.2))
        x = np.arange(len(methods))
        width = 0.58

        ax.bar(x, relu, width, label="ReLU", color=STACK_COLORS["relu"], edgecolor="white", linewidth=0.6)
        ax.bar(x, gelu, width, bottom=relu, label="GELU", color=STACK_COLORS["gelu"], edgecolor="white", linewidth=0.6)
        ax.bar(x, softmax, width, bottom=relu + gelu, label="Softmax", color=STACK_COLORS["softmax"], edgecolor="white", linewidth=0.6)
        ax.bar(x, others, width, bottom=relu + gelu + softmax, label="Others", color=STACK_COLORS["others"], edgecolor="white", linewidth=0.6)

        for idx, total in enumerate(totals):
            ax.text(idx, total + totals.max() * 0.02, f"{total:.1f}s", ha="center", va="bottom", fontsize=10, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(methods)
        ax.set_ylabel("Inference Time (s)")
        ax.set_title(f"End-to-End Inference Time Comparison ({network})", pad=10, fontweight="bold")
        ax.set_ylim(0, totals.max() * 1.14)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper left", ncol=4, framealpha=0.95)
        ax.set_axisbelow(True)

        plt.tight_layout()
        stem = output_dir / f"e2e_comparison_{network}_degree14"
        plt.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
        plt.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(fig)


def plot_four_metrics(figure_data: dict, output_dir: Path) -> None:
    methods = figure_data["method_sequence"]
    ops = ["ReLU", "GELU", "Softmax"]
    metric_order = [
        ("Communication (GB)", "Comm. (GB)"),
        ("Rounds", "Rounds"),
        ("LAN Time (s)", "Time (s)"),
        ("WAN Time (s)", "Time (s)"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.5))
    x = np.arange(len(ops))
    width = 0.18

    for ax, (metric_name, ylabel) in zip(axes, metric_order):
        max_val = 0.0
        metric_payload = figure_data["four_metrics"][metric_name]
        for idx, method in enumerate(methods):
            values = [metric_payload[op][idx] for op in ops]
            max_val = max(max_val, max(values))
            ax.bar(
                x + (idx - 1.5) * width,
                values,
                width,
                label=method,
                color=BAR_COLORS[method],
                edgecolor="#333333",
                linewidth=0.5,
                hatch=HATCHES[method],
                alpha=0.9,
            )
        ax.set_xlabel(metric_name if metric_name not in ("LAN Time (s)", "WAN Time (s)") else metric_name.replace(" (s)", ""))
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(ops)
        ax.set_ylim(0, max_val * 1.18)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_axisbelow(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.05), framealpha=0.95, fontsize=9)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    stem = output_dir / "four_metrics_1x4_degree14"
    plt.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot end-to-end degree comparison figures.")
    parser.add_argument("--paper-table-json", type=Path, required=True)
    parser.add_argument("--figure-data-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_data = _load(args.figure_data_json)
    _ = _load(args.paper_table_json)

    plot_e2e_breakdown(figure_data, args.output_dir)
    plot_four_metrics(figure_data, args.output_dir)


if __name__ == "__main__":
    main()
