#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, Iterable, List, Tuple

GB = 1024 ** 3
TASK_ORDER = ["bert_qnli", "vit_base224", "3dgs"]
TASK_DISPLAY = {
    "bert_qnli": "Transformer (BERT-base / QNLI, L=128)",
    "vit_base224": "ViT-base (224x224, 1 sample)",
    "3dgs": "Template-based 3DGS",
}
NETWORK_ORDER = ["LAN", "WAN"]
METHOD_ORDER = ["shaft", "degree8", "degree14"]
METHOD_DISPLAY = {
    "shaft": "SHAFT (Fourier GELU)",
    "degree8": "degree-8 (ours)",
    "degree14": "degree-14 (ours)",
}


def _load_json(path: Path) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _safe_stdev(values: List[float]) -> float:
    return stdev(values) if len(values) > 1 else 0.0


def _stats(values: Iterable[float]) -> Dict[str, float]:
    data = list(values)
    return {
        "mean": float(mean(data)),
        "std": float(_safe_stdev(data)),
        "min": float(min(data)),
        "max": float(max(data)),
    }


def _run_id_from_dir(run_dir: Path) -> int:
    return int(run_dir.name.split("_")[1])


def _task_metric_name(task: str) -> str:
    if task == "bert_qnli":
        return "accuracy"
    return "n/a"


def _build_record(task: str, network: str, method: str, run_dir: Path) -> Dict[str, object]:
    result_path = run_dir / "result.json"
    if result_path.exists():
        payload = _load_json(result_path)
        return {
            "task": task,
            "network": network,
            "method": method,
            "run_id": _run_id_from_dir(run_dir),
            "runtime_seconds": float(payload.get("runtime_seconds", 0.0)),
            "comm_gb": float(payload.get("comm_bytes", 0.0) or 0.0) / GB,
            "rounds": int(payload.get("comm_rounds", 0) or 0),
            "task_metric": float(payload.get("accuracy", 0.0) or 0.0) if task == "bert_qnli" else None,
            "source_path": str(result_path),
        }

    stats_path = run_dir / "stats.json"
    if not stats_path.exists():
        raise FileNotFoundError(f"missing result artifact under {run_dir}")
    payload = _load_json(stats_path)
    perf = payload["performance_summary"]
    return {
        "task": task,
        "network": network,
        "method": method,
        "run_id": _run_id_from_dir(run_dir),
        "runtime_seconds": float(perf["total_time_seconds"]),
        "comm_gb": float(perf["total_comm_bytes"]) / GB,
        "rounds": int(perf["total_comm_rounds"]),
        "task_metric": None,
        "source_path": str(stats_path),
    }


def _collect_records(result_root: Path) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    for task in TASK_ORDER:
        for network in NETWORK_ORDER:
            for method in METHOD_ORDER:
                method_root = result_root / "raw" / task / network / method
                if not method_root.exists():
                    raise FileNotFoundError(f"missing method directory: {method_root}")
                run_dirs = sorted(path for path in method_root.iterdir() if path.is_dir() and path.name.startswith("run_"))
                if not run_dirs:
                    raise ValueError(f"no run directories found under {method_root}")
                for run_dir in run_dirs:
                    records.append(_build_record(task, network, method, run_dir))
    return sorted(
        records,
        key=lambda item: (
            TASK_ORDER.index(item["task"]),
            NETWORK_ORDER.index(item["network"]),
            METHOD_ORDER.index(item["method"]),
            item["run_id"],
        ),
    )


def _aggregate(records: List[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[str, str, str], List[Dict[str, object]]] = defaultdict(list)
    for record in records:
        grouped[(record["task"], record["network"], record["method"])].append(record)

    rows: List[Dict[str, object]] = []
    for task in TASK_ORDER:
        for network in NETWORK_ORDER:
            for method in METHOD_ORDER:
                items = grouped[(task, network, method)]
                row = {"task": task, "network": network, "method": method, "run_count": len(items)}
                for metric in ("runtime_seconds", "comm_gb", "rounds"):
                    metric_stats = _stats([float(item[metric]) for item in items])
                    for stat_name, stat_value in metric_stats.items():
                        row[f"{metric}_{stat_name}"] = stat_value
                task_metric_values = [item["task_metric"] for item in items if item["task_metric"] is not None]
                if task_metric_values:
                    metric_stats = _stats([float(value) for value in task_metric_values])
                    for stat_name, stat_value in metric_stats.items():
                        row[f"task_metric_{stat_name}"] = stat_value
                rows.append(row)
    return rows


def _build_paper_table(summary_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for task in TASK_ORDER:
        for method in METHOD_ORDER:
            lan_row = next(item for item in summary_rows if item["task"] == task and item["network"] == "LAN" and item["method"] == method)
            wan_row = next(item for item in summary_rows if item["task"] == task and item["network"] == "WAN" and item["method"] == method)
            rows.append(
                {
                    "Task": TASK_DISPLAY[task],
                    "Framework": METHOD_DISPLAY[method],
                    "LAN": round(lan_row["runtime_seconds_mean"], 2),
                    "WAN": round(wan_row["runtime_seconds_mean"], 2),
                    "Comm.": round(lan_row["comm_gb_mean"], 2),
                    "Rd.": int(round(lan_row["rounds_mean"])),
                    "Metric": round(float(lan_row.get("task_metric_mean", 0.0)), 4) if task == "bert_qnli" else "n/a",
                    "MetricName": _task_metric_name(task),
                }
            )
    return rows


def _build_figure_data(summary_rows: List[Dict[str, object]]) -> Dict[str, object]:
    payload: Dict[str, object] = {"tasks": []}
    for task in TASK_ORDER:
        task_entry = {"task": task, "display": TASK_DISPLAY[task], "methods": []}
        for method in METHOD_ORDER:
            lan_row = next(item for item in summary_rows if item["task"] == task and item["network"] == "LAN" and item["method"] == method)
            wan_row = next(item for item in summary_rows if item["task"] == task and item["network"] == "WAN" and item["method"] == method)
            task_entry["methods"].append(
                {
                    "method": METHOD_DISPLAY[method],
                    "lan_time": lan_row["runtime_seconds_mean"],
                    "wan_time": wan_row["runtime_seconds_mean"],
                    "comm_gb": lan_row["comm_gb_mean"],
                    "rounds": lan_row["rounds_mean"],
                }
            )
        payload["tasks"].append(task_entry)
    return payload


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize multi-task end-to-end runs.")
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--summary-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.summary_dir.mkdir(parents=True, exist_ok=True)
    records = _collect_records(args.result_root)
    summary_rows = _aggregate(records)
    paper_table = _build_paper_table(summary_rows)
    figure_data = _build_figure_data(summary_rows)

    _write_csv(args.summary_dir / "per_run.csv", records)
    _write_csv(args.summary_dir / "summary_rows.csv", summary_rows)
    _write_csv(args.summary_dir / "paper_table.csv", paper_table)
    with open(args.summary_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump({"records": records, "summary_rows": summary_rows}, handle, indent=2)
    with open(args.summary_dir / "paper_table.json", "w", encoding="utf-8") as handle:
        json.dump({"rows": paper_table}, handle, indent=2)
    with open(args.summary_dir / "figure_data.json", "w", encoding="utf-8") as handle:
        json.dump(figure_data, handle, indent=2)


if __name__ == "__main__":
    main()
