#!/usr/bin/env python3

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from approx_sensitivity_common import TEST_ROOT, load_json


TASKS = ["bert_sst2", "bert_qnli", "3dgs"]
CONFIGS = ["A1", "A2", "A3", "A4", "A5"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result_root", type=str, required=True)
    parser.add_argument("--summary_dir", type=str, required=True)
    return parser.parse_args()


def plot_scatter(result_root: Path, summary_dir: Path) -> None:
    plt.figure(figsize=(7, 5))
    for task in TASKS:
        xs = []
        ys = []
        labels = []
        for config in CONFIGS:
            result_path = result_root / "runs" / task / config / "result.json"
            if not result_path.exists():
                continue
            payload = load_json(result_path)
            xs.append(float(payload["operator_error"]))
            ys.append(float(payload["task_deg"]))
            labels.append(config)
        if not xs:
            continue
        plt.scatter(xs, ys, label=task, s=60)
        for x, y, label in zip(xs, ys, labels):
            plt.annotate(label, (x, y), fontsize=8, xytext=(4, 4), textcoords="offset points")
    plt.xlabel("operator_error")
    plt.ylabel("task_deg")
    plt.title("Operator Error vs Task Degradation")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(summary_dir / "operator_vs_task_deg.png", dpi=160)
    plt.close()


def plot_sensitivity_bar(summary_json: Path, summary_dir: Path) -> None:
    payload = load_json(summary_json)
    sensitivity_by_task = payload["sensitivity_by_task"]
    tasks = list(sensitivity_by_task.keys())
    values = [float(sensitivity_by_task[task]) for task in tasks]
    plt.figure(figsize=(6, 4))
    plt.bar(tasks, values, color=["#4E79A7", "#59A14F", "#E15759"][: len(tasks)])
    plt.ylabel("mean sensitivity")
    plt.title("Mean Sensitivity By Task")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(summary_dir / "sensitivity_by_task.png", dpi=160)
    plt.close()


def build_qualitative_panel(result_root: Path, summary_dir: Path) -> None:
    image_paths = [
        result_root / "reference" / "3dgs" / "qualitative" / "front_gt.png",
        result_root / "reference" / "3dgs" / "qualitative" / "front_current.png",
        result_root / "runs" / "3dgs" / "A1" / "subjects" / "128" / "qualitative" / "front_current.png",
        result_root / "runs" / "3dgs" / "A4" / "subjects" / "128" / "qualitative" / "front_current.png",
    ]
    labels = ["GT", "Plaintext", "A1", "A4"]
    if not all(path.exists() for path in image_paths):
        return

    images = [Image.open(path).convert("RGB") for path in image_paths]
    width, height = images[0].size
    panel = Image.new("RGB", (width * len(images), height + 30), color=(255, 255, 255))
    for index, image in enumerate(images):
        panel.paste(image, (index * width, 30))
    plt.figure(figsize=(12, 4))
    plt.imshow(np.asarray(panel))
    plt.axis("off")
    for index, label in enumerate(labels):
        plt.text(index * width + width / 2, 15, label, ha="center", va="center", fontsize=12)
    plt.tight_layout()
    plt.savefig(summary_dir / "qualitative_3dgs_panel.png", dpi=160, bbox_inches="tight")
    plt.close()


def main() -> None:
    args = parse_args()
    result_root = Path(args.result_root)
    summary_dir = Path(args.summary_dir)
    summary_dir.mkdir(parents=True, exist_ok=True)
    doc_dir = TEST_ROOT / "doc" / "approx_sensitivity"
    doc_dir.mkdir(parents=True, exist_ok=True)

    plot_scatter(result_root, summary_dir)
    plot_sensitivity_bar(summary_dir / "summary.json", summary_dir)
    build_qualitative_panel(result_root, summary_dir)

    for png_path in summary_dir.glob("*.png"):
        target = doc_dir / png_path.name
        target.write_bytes(png_path.read_bytes())


if __name__ == "__main__":
    main()
