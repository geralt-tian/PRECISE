#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, Iterable, List, Tuple

GB = 1024 ** 3
NETWORK_ORDER = ["LAN", "WAN"]
METHOD_ORDER = ["degree8", "degree14"]
METHOD_DISPLAY = {
    "degree8": "degree-8 (ours)",
    "degree14": "degree-14 (ours)",
}
BASELINES = {
    "CrypTen+BOLT": {
        "table": {"LAN": 315.60, "WAN": 3431.29, "Comm.": 36.95, "Rd.": 2831},
        "lan": {"relu": 106.56, "gelu": 80.42, "softmax": 109.19},
        "wan": {"relu": 1068.83, "gelu": 830.73, "softmax": 1231.19},
        "ops": {
            "ReLU": {"comm_gb": 12.35, "rounds": 126},
            "GELU": {"comm_gb": 9.32, "rounds": 264},
            "Softmax": {"comm_gb": 12.51, "rounds": 1512},
        },
    },
    "SHAFT": {
        "table": {"LAN": 347.44, "WAN": 3629.72, "Comm.": 40.74, "Rd.": 1775},
        "lan": {"relu": 106.60, "gelu": 71.86, "softmax": 149.43},
        "wan": {"relu": 1068.81, "gelu": 742.40, "softmax": 1517.79},
        "ops": {
            "ReLU": {"comm_gb": 12.35, "rounds": 126},
            "GELU": {"comm_gb": 8.33, "rounds": 228},
            "Softmax": {"comm_gb": 17.29, "rounds": 492},
        },
    },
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


def _build_record(network: str, method: str, run_dir: Path) -> Dict[str, object]:
    payload = _load_json(run_dir / "stats.json")
    perf = payload["performance_summary"]
    op_totals = payload["operator_summary"]["totals"]
    total_time_s = float(perf["total_time_seconds"])
    relu_time = float(op_totals["relu"]["time"])
    gelu_time = float(op_totals["gelu"]["time"])
    softmax_time = float(op_totals["softmax"]["time"])
    others_time = total_time_s - relu_time - gelu_time - softmax_time

    return {
        "network": network,
        "method": method,
        "run_id": _run_id_from_dir(run_dir),
        "total_time_s": total_time_s,
        "total_comm_gb": float(perf["total_comm_bytes"]) / GB,
        "total_rounds": int(perf["total_comm_rounds"]),
        "relu_time_s": relu_time,
        "gelu_time_s": gelu_time,
        "softmax_time_s": softmax_time,
        "others_time_s": others_time,
        "relu_comm_gb": float(op_totals["relu"]["comm_bytes"]) / GB,
        "gelu_comm_gb": float(op_totals["gelu"]["comm_bytes"]) / GB,
        "softmax_comm_gb": float(op_totals["softmax"]["comm_bytes"]) / GB,
        "relu_rounds": int(op_totals["relu"]["rounds"]),
        "gelu_rounds": int(op_totals["gelu"]["rounds"]),
        "softmax_rounds": int(op_totals["softmax"]["rounds"]),
        "stats_path": str(run_dir / "stats.json"),
    }


def _collect_records(result_root: Path) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    for network in NETWORK_ORDER:
        for method in METHOD_ORDER:
            method_root = result_root / "raw" / network / method
            if not method_root.exists():
                raise FileNotFoundError(f"missing method directory: {method_root}")
            run_dirs = sorted(path for path in method_root.iterdir() if path.is_dir() and path.name.startswith("run_"))
            if not run_dirs:
                raise ValueError(f"no run directories found under {method_root}")
            for run_dir in run_dirs:
                records.append(_build_record(network, method, run_dir))
    return sorted(records, key=lambda item: (NETWORK_ORDER.index(item["network"]), METHOD_ORDER.index(item["method"]), item["run_id"]))


def _aggregate(records: List[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[str, str], List[Dict[str, object]]] = defaultdict(list)
    for record in records:
        grouped[(record["network"], record["method"])].append(record)

    rows: List[Dict[str, object]] = []
    metrics = [
        "total_time_s",
        "total_comm_gb",
        "total_rounds",
        "relu_time_s",
        "gelu_time_s",
        "softmax_time_s",
        "others_time_s",
        "relu_comm_gb",
        "gelu_comm_gb",
        "softmax_comm_gb",
        "relu_rounds",
        "gelu_rounds",
        "softmax_rounds",
    ]
    for network in NETWORK_ORDER:
        for method in METHOD_ORDER:
            items = grouped[(network, method)]
            row = {"network": network, "method": method, "run_count": len(items)}
            for metric in metrics:
                metric_stats = _stats([float(item[metric]) for item in items])
                for stat_name, stat_value in metric_stats.items():
                    row[f"{metric}_{stat_name}"] = stat_value
            rows.append(row)
    return rows


def _build_paper_table(summary_rows: List[Dict[str, object]]) -> Dict[str, object]:
    rows = []
    for baseline_name in ("CrypTen+BOLT", "SHAFT"):
        table = BASELINES[baseline_name]["table"]
        rows.append(
            {
                "Framework": baseline_name,
                "LAN": table["LAN"],
                "WAN": table["WAN"],
                "Comm.": table["Comm."],
                "Rd.": table["Rd."],
                "provenance": "frozen_baseline_from_benchmark_results_md",
            }
        )
    for method in METHOD_ORDER:
        lan_row = next(item for item in summary_rows if item["network"] == "LAN" and item["method"] == method)
        wan_row = next(item for item in summary_rows if item["network"] == "WAN" and item["method"] == method)
        rows.append(
            {
                "Framework": METHOD_DISPLAY[method],
                "LAN": round(lan_row["total_time_s_mean"], 2),
                "WAN": round(wan_row["total_time_s_mean"], 2),
                "Comm.": round(lan_row["total_comm_gb_mean"], 2),
                "Rd.": int(round(lan_row["total_rounds_mean"])),
                "provenance": "new_degree_experiments",
            }
        )
    return {"generated_at": datetime.utcnow().isoformat() + "Z", "rows": rows}


def _build_figure_data(summary_rows: List[Dict[str, object]]) -> Dict[str, object]:
    e2e = {"LAN": [], "WAN": []}
    for baseline_name in ("CrypTen+BOLT", "SHAFT"):
        for network in NETWORK_ORDER:
            parts = BASELINES[baseline_name]["lan" if network == "LAN" else "wan"]
            total = BASELINES[baseline_name]["table"][network]
            e2e[network].append(
                {
                    "method": baseline_name,
                    "relu": parts["relu"],
                    "gelu": parts["gelu"],
                    "softmax": parts["softmax"],
                    "others": total - parts["relu"] - parts["gelu"] - parts["softmax"],
                    "total": total,
                }
            )
    for method in METHOD_ORDER:
        for network in NETWORK_ORDER:
            row = next(item for item in summary_rows if item["network"] == network and item["method"] == method)
            e2e[network].append(
                {
                    "method": METHOD_DISPLAY[method],
                    "relu": row["relu_time_s_mean"],
                    "gelu": row["gelu_time_s_mean"],
                    "softmax": row["softmax_time_s_mean"],
                    "others": row["others_time_s_mean"],
                    "total": row["total_time_s_mean"],
                }
            )

    op_metrics = {
        "Communication (GB)": defaultdict(list),
        "Rounds": defaultdict(list),
        "LAN Time (s)": defaultdict(list),
        "WAN Time (s)": defaultdict(list),
    }
    ops = ["ReLU", "GELU", "Softmax"]
    method_sequence = ["CrypTen+BOLT", "SHAFT", "degree-8 (ours)", "degree-14 (ours)"]
    for op in ops:
        for baseline_name in ("CrypTen+BOLT", "SHAFT"):
            op_metrics["Communication (GB)"][op].append(BASELINES[baseline_name]["ops"][op]["comm_gb"])
            op_metrics["Rounds"][op].append(BASELINES[baseline_name]["ops"][op]["rounds"])
            op_metrics["LAN Time (s)"][op].append(BASELINES[baseline_name]["lan"][op.lower()])
            op_metrics["WAN Time (s)"][op].append(BASELINES[baseline_name]["wan"][op.lower()])
        for method in METHOD_ORDER:
            lan_row = next(item for item in summary_rows if item["network"] == "LAN" and item["method"] == method)
            wan_row = next(item for item in summary_rows if item["network"] == "WAN" and item["method"] == method)
            prefix = op.lower()
            op_metrics["Communication (GB)"][op].append(lan_row[f"{prefix}_comm_gb_mean"])
            op_metrics["Rounds"][op].append(int(round(lan_row[f"{prefix}_rounds_mean"])))
            op_metrics["LAN Time (s)"][op].append(lan_row[f"{prefix}_time_s_mean"])
            op_metrics["WAN Time (s)"][op].append(wan_row[f"{prefix}_time_s_mean"])

    return {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "method_sequence": method_sequence,
        "e2e": e2e,
        "four_metrics": {metric: {op: list(values) for op, values in per_op.items()} for metric, per_op in op_metrics.items()},
    }


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize end-to-end degree-8 / degree-14 runs.")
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
    _write_csv(args.summary_dir / "mean_std.csv", summary_rows)
    _write_csv(args.summary_dir / "paper_table.csv", paper_table["rows"])
    with open(args.summary_dir / "per_run.json", "w", encoding="utf-8") as handle:
        json.dump(records, handle, indent=2)
    with open(args.summary_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump({"records": records, "summary_rows": summary_rows}, handle, indent=2)
    with open(args.summary_dir / "paper_table.json", "w", encoding="utf-8") as handle:
        json.dump(paper_table, handle, indent=2)
    with open(args.summary_dir / "figure_data.json", "w", encoding="utf-8") as handle:
        json.dump(figure_data, handle, indent=2)


if __name__ == "__main__":
    main()
