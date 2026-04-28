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

BAR_COLORS = {
    "CrypTen+BOLT": "#C0504D",
    "SHAFT (Fourier GELU)": "#70AD47",
    "degree-8 (ours)": "#4472C4",
    "degree-14 (ours)": "#2A6F97",
}
HATCHES = {
    "CrypTen+BOLT": "///",
    "SHAFT (Fourier GELU)": "...",
    "degree-8 (ours)": "",
    "degree-14 (ours)": "\\\\\\",
}


def _load(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _plot_runtime_panels(figure_data: dict, output_dir: Path) -> None:
    tasks = figure_data["tasks"]
    fig, axes = plt.subplots(1, len(tasks), figsize=(14, 3.8), sharey=False)
    if len(tasks) == 1:
        axes = [axes]
    width = 0.18
    for ax, task in zip(axes, tasks):
        methods = [item["method"] for item in task["methods"]]
        x = np.arange(2)
        for idx, method in enumerate(methods):
            values = [task["methods"][idx]["lan_time"], task["methods"][idx]["wan_time"]]
            offset = idx - (len(methods) - 1) / 2
            ax.bar(
                x + offset * width,
                values,
                width,
                label=method,
                color=BAR_COLORS[method],
                edgecolor="#333333",
                linewidth=0.5,
                hatch=HATCHES[method],
                alpha=0.92,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(["LAN", "WAN"])
        ax.set_title(task["display"])
        ax.set_ylabel("Time (s)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_axisbelow(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.05), framealpha=0.95)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    stem = output_dir / "multitask_runtime_panels"
    plt.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _plot_summary_metrics(figure_data: dict, output_dir: Path) -> None:
    tasks = figure_data["tasks"]
    preferred_order = ["CrypTen+BOLT", "SHAFT (Fourier GELU)", "degree-8 (ours)", "degree-14 (ours)"]
    method_sequence = [method for method in preferred_order if any(method == item["method"] for task in tasks for item in task["methods"])]
    metric_order = [
        ("lan_time", "LAN Time (s)"),
        ("wan_time", "WAN Time (s)"),
        ("comm_gb", "Comm. (GB)"),
        ("rounds", "Rounds"),
    ]
    x = np.arange(len(tasks))
    width = 0.22
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, (metric_key, title) in zip(axes, metric_order):
        max_val = 0.0
        for idx, method in enumerate(method_sequence):
            values = []
            for task in tasks:
                matched = next((item for item in task["methods"] if item["method"] == method), None)
                values.append(float("nan") if matched is None else matched[metric_key])
            finite_values = [value for value in values if not np.isnan(value)]
            if finite_values:
                max_val = max(max_val, max(finite_values))
            offset = idx - (len(method_sequence) - 1) / 2
            ax.bar(
                x + offset * width,
                values,
                width,
                label=method,
                color=BAR_COLORS[method],
                edgecolor="#333333",
                linewidth=0.5,
                hatch=HATCHES[method],
                alpha=0.92,
            )
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([task["display"] for task in tasks], rotation=10, ha="right")
        ax.set_ylim(0, max_val * 1.18)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_axisbelow(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08), framealpha=0.95)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    stem = output_dir / "multitask_four_metrics"
    plt.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot multi-task end-to-end comparison figures.")
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = _load(args.summary_json)
    figure_data = _load(args.summary_json.parent / "figure_data.json")
    _ = summary
    _plot_runtime_panels(figure_data, args.output_dir)
    _plot_summary_metrics(figure_data, args.output_dir)


if __name__ == "__main__":
    main()
