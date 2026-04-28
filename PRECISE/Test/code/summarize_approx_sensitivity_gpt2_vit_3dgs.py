#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

from approx_sensitivity_common import markdown_table, format_float, load_json, write_json


TASKS = ["gpt2_len128", "vit_base224", "3dgs"]
CONFIGS = ["shaft", "degree14"]
TASK_DISPLAY = {
    "gpt2_len128": "GPT-2",
    "vit_base224": "ViT",
    "3dgs": "3DGS",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result_root", type=Path, required=True)
    parser.add_argument("--summary_dir", type=Path, required=True)
    return parser.parse_args()


def _load_existing(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    return load_json(path)


def _load_results(result_root: Path) -> Dict[str, Dict[str, object]]:
    loaded: Dict[str, Dict[str, object]] = {}
    for task in TASKS:
        for config in CONFIGS:
            result_path = result_root / "runs" / task / config / "result.json"
            if result_path.exists():
                loaded[f"{task}:{config}"] = load_json(result_path)
    return loaded


def _reference_row(task: str, payload: Dict[str, object]) -> List[object]:
    if task == "3dgs":
        return [TASK_DISPLAY[task], "P0", "n/a", "n/a", format_float(payload.get("avg_psnr_vs_gt"), 3), format_float(payload.get("avg_ssim_vs_gt"), 4), format_float(0.0)]
    return [TASK_DISPLAY[task], "P0", format_float(1.0), format_float(0.0), "n/a", "n/a", format_float(0.0)]


def _result_row(task: str, config: str, payload: Dict[str, object]) -> List[object]:
    if task == "3dgs":
        return [
            TASK_DISPLAY[task],
            config,
            "n/a",
            "n/a",
            format_float(payload.get("psnr_vs_gt"), 3),
            format_float(payload.get("ssim_vs_gt"), 4),
            format_float(payload.get("task_deg")),
        ]
    return [
        TASK_DISPLAY[task],
        config,
        format_float(payload.get("agreement_vs_P0")),
        format_float(payload.get("flip_rate_vs_P0")),
        "n/a",
        "n/a",
        format_float(payload.get("task_deg")),
    ]


def main() -> None:
    args = parse_args()
    args.summary_dir.mkdir(parents=True, exist_ok=True)

    references = {
        task: load_json(args.result_root / "reference" / task / "reference_summary.json")
        for task in TASKS
    }
    results = _load_results(args.result_root)

    task_rows: List[List[object]] = []
    operator_rows: List[List[object]] = []
    csv_rows: List[Dict[str, object]] = []

    for task in TASKS:
        task_rows.append(_reference_row(task, references[task]))
        csv_rows.append(
            {
                "task_id": task,
                "config_id": "P0",
                "sample_count": references[task].get("sample_count"),
                "runtime_seconds": references[task].get("runtime_seconds"),
                "task_deg": 0.0,
                "sensitivity": 0.0,
            }
        )
        for config in CONFIGS:
            payload = results[f"{task}:{config}"]
            task_rows.append(_result_row(task, config, payload))
            operator_rows.append(
                [
                    TASK_DISPLAY[task],
                    config,
                    format_float(payload.get("softmax_rel_l2")),
                    format_float(payload.get("gelu_rel_l2")),
                    format_float(payload.get("operator_error")),
                    format_float(payload.get("sensitivity")),
                ]
            )
            csv_rows.append(
                {
                    key: value
                    for key, value in payload.items()
                    if isinstance(value, (str, int, float, bool)) or value is None
                }
            )

    sensitivity_by_task = {}
    task_deg_by_task = {}
    for task in TASKS:
        task_payloads = [results[f"{task}:{config}"] for config in CONFIGS]
        sensitivity_by_task[task] = sum(float(item["sensitivity"]) for item in task_payloads) / len(task_payloads)
        task_deg_by_task[task] = {
            config: float(results[f"{task}:{config}"]["task_deg"])
            for config in CONFIGS
        }

    conclusion_supported = (
        sensitivity_by_task["3dgs"] > sensitivity_by_task["gpt2_len128"]
        and sensitivity_by_task["3dgs"] > sensitivity_by_task["vit_base224"]
    )
    summary_payload = {
        "references": references,
        "results": results,
        "sensitivity_by_task": sensitivity_by_task,
        "task_deg_by_task": task_deg_by_task,
        "conclusion_supported": conclusion_supported,
        "conclusion_text": (
            "GPT-2 and ViT remain insensitive to operator approximation, while 3DGS is the most sensitive task."
            if conclusion_supported
            else "Current runs do not support the intended sensitivity ranking."
        ),
    }
    write_json(args.summary_dir / "summary.json", summary_payload)

    with open(args.summary_dir / "all_results.csv", "w", encoding="utf-8", newline="") as handle:
        fieldnames = sorted({key for row in csv_rows for key in row.keys()})
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    markdown_text = "\n".join(
        [
            "# Plaintext Approximation Sensitivity Summary",
            "",
            f"- Conclusion supported: `{conclusion_supported}`",
            f"- Conclusion: {summary_payload['conclusion_text']}",
            "",
            "## Task Metrics",
            "",
            markdown_table(
                ["task", "config", "agreement_vs_P0", "flip_rate_vs_P0", "psnr_vs_gt", "ssim_vs_gt", "task_deg"],
                task_rows,
            ),
            "",
            "## Operator Metrics",
            "",
            markdown_table(
                ["task", "config", "softmax_rel_l2", "gelu_rel_l2", "operator_error", "sensitivity"],
                operator_rows,
            ),
            "",
            "## Mean Sensitivity By Task",
            "",
            markdown_table(
                ["task", "mean_sensitivity"],
                [[TASK_DISPLAY[task], format_float(value)] for task, value in sensitivity_by_task.items()],
            ),
            "",
        ]
    )
    (args.summary_dir / "summary.md").write_text(markdown_text, encoding="utf-8")


if __name__ == "__main__":
    main()
