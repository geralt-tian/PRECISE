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

from compare_final_outputs import compare_files


MB = 1024 * 1024
NETWORK_ORDER = ["LAN", "WAN"]
CONFIG_ORDER = [
    "softmax64_gelu64",
    "softmax32_gelu64",
    "softmax64_gelu32",
    "softmax32_gelu32",
]
BASELINE_CONFIG = "softmax64_gelu64"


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


def _load_json(path: Path) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _run_id_from_dir(run_dir: Path) -> int:
    return int(run_dir.name.split("_")[1])


def _build_record(network: str, config_name: str, run_dir: Path) -> Dict[str, object]:
    stats_path = run_dir / "stats.json"
    payload = _load_json(stats_path)
    perf = payload["performance_summary"]
    exp = payload["experiment_config"]
    artifacts = payload.get("artifacts", {})
    final_outputs_path = Path(artifacts.get("final_outputs", run_dir / "final_outputs.pt"))
    if not final_outputs_path.is_absolute():
        final_outputs_path = run_dir / final_outputs_path
    record = {
        "network": network,
        "config": config_name,
        "run_id": _run_id_from_dir(run_dir),
        "softmax_compare_bitwidth": int(exp["softmax_rk2_compare_bitwidth"]),
        "gelu_compare_bitwidth": int(exp["gelu_rk8_compare_bitwidth"]),
        "online_comm_mb": float(perf["online_comm_bytes"] / MB),
        "offline_comm_mb": float(perf["offline_comm_bytes"] / MB),
        "total_comm_mb": float(perf["total_comm_bytes"] / MB),
        "total_time_s": float(perf["total_time_seconds"]),
        "total_rounds": int(perf["total_comm_rounds"]),
        "online_rounds": int(perf["online_comm_rounds"]),
        "offline_rounds": int(perf["offline_comm_rounds"]),
        "stats_path": str(stats_path),
        "run_log_path": str(run_dir / "run.log"),
        "splats_ply_path": str(artifacts.get("splats_ply", run_dir / "splats.ply")),
        "final_outputs_path": str(final_outputs_path),
    }
    return record


def _collect_records(e2e_root: Path) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    raw_root = e2e_root / "raw"
    for network in NETWORK_ORDER:
        for config_name in CONFIG_ORDER:
            config_dir = raw_root / network / config_name
            if not config_dir.exists():
                raise FileNotFoundError(f"missing config directory: {config_dir}")
            run_dirs = sorted((path for path in config_dir.iterdir() if path.is_dir() and path.name.startswith("run_")), key=lambda path: path.name)
            if not run_dirs:
                raise ValueError(f"no run directories found under {config_dir}")
            for run_dir in run_dirs:
                for required_name in ("stats.json", "run.log", "splats.ply", "final_outputs.pt"):
                    if not (run_dir / required_name).exists():
                        raise FileNotFoundError(f"missing {required_name}: {run_dir / required_name}")
                records.append(_build_record(network, config_name, run_dir))
    return sorted(records, key=lambda item: (NETWORK_ORDER.index(item["network"]), CONFIG_ORDER.index(item["config"]), item["run_id"]))


def _aggregate(records: List[Dict[str, object]]) -> List[Dict[str, object]]:
    grouped: Dict[Tuple[str, str], List[Dict[str, object]]] = defaultdict(list)
    for record in records:
        grouped[(record["network"], record["config"])].append(record)

    rows: List[Dict[str, object]] = []
    for network in NETWORK_ORDER:
        for config_name in CONFIG_ORDER:
            items = grouped[(network, config_name)]
            row = {
                "network": network,
                "config": config_name,
                "run_count": len(items),
                "softmax_compare_bitwidth": items[0]["softmax_compare_bitwidth"],
                "gelu_compare_bitwidth": items[0]["gelu_compare_bitwidth"],
            }
            for metric in ("online_comm_mb", "offline_comm_mb", "total_comm_mb", "total_time_s", "total_rounds"):
                metric_stats = _stats([float(item[metric]) for item in items])
                for stat_name, stat_value in metric_stats.items():
                    row[f"{metric}_{stat_name}"] = stat_value
            rows.append(row)
    return rows


def _compare_outputs(records: List[Dict[str, object]], atol: float, rtol: float) -> List[Dict[str, object]]:
    by_key = {(record["network"], record["config"], record["run_id"]): record for record in records}
    rows: List[Dict[str, object]] = []
    for network in NETWORK_ORDER:
        for config_name in CONFIG_ORDER:
            if config_name == BASELINE_CONFIG:
                continue
            run_ids = sorted(
                record["run_id"]
                for record in records
                if record["network"] == network and record["config"] == config_name
            )
            for run_id in run_ids:
                baseline = by_key[(network, BASELINE_CONFIG, run_id)]
                candidate = by_key[(network, config_name, run_id)]
                diff = compare_files(Path(baseline["final_outputs_path"]), Path(candidate["final_outputs_path"]), atol=atol, rtol=rtol)
                row = {
                    "network": network,
                    "baseline_config": BASELINE_CONFIG,
                    "candidate_config": config_name,
                    "run_id": run_id,
                    "atol": atol,
                    "rtol": rtol,
                    "global_max_abs_diff": diff["global"]["max_abs_diff"],
                    "global_mean_abs_diff": diff["global"]["mean_abs_diff"],
                    "global_rmse": diff["global"]["rmse"],
                    "allclose": diff["global"]["allclose"],
                    "reference_path": diff["reference_path"],
                    "candidate_path": diff["candidate_path"],
                }
                for field, field_stats in diff["fields"].items():
                    row[f"{field}_max_abs_diff"] = field_stats["max_abs_diff"]
                    row[f"{field}_mean_abs_diff"] = field_stats["mean_abs_diff"]
                    row[f"{field}_rmse"] = field_stats["rmse"]
                    row[f"{field}_allclose"] = field_stats["allclose"]
                rows.append(row)
    return rows


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _format_float(value: object, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    value = float(value)
    if value != 0.0 and abs(value) < 0.0001:
        return f"{value:.6e}"
    return f"{value:.{digits}f}"


def _build_markdown(summary_rows: List[Dict[str, object]], diff_rows: List[Dict[str, object]]) -> str:
    lines: List[str] = []
    lines.append("# E2E Compare32 Summary")
    lines.append("")
    lines.append(f"Generated at: {datetime.utcnow().isoformat()}Z")
    lines.append("")
    for network in NETWORK_ORDER:
        lines.append(f"## {network} Mean ± Std")
        lines.append("")
        lines.append("| Config | Softmax Compare | GELU Compare | Time (s) | Total Comm (MB) | Total Rounds |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for row in [item for item in summary_rows if item["network"] == network]:
            lines.append(
                "| {config} | {softmax} | {gelu} | {time} ± {time_std} | {comm} ± {comm_std} | {rounds} ± {rounds_std} |".format(
                    config=row["config"],
                    softmax=row["softmax_compare_bitwidth"],
                    gelu=row["gelu_compare_bitwidth"],
                    time=_format_float(row["total_time_s_mean"], 2),
                    time_std=_format_float(row["total_time_s_std"], 2),
                    comm=_format_float(row["total_comm_mb_mean"], 4),
                    comm_std=_format_float(row["total_comm_mb_std"], 4),
                    rounds=_format_float(row["total_rounds_mean"], 0),
                    rounds_std=_format_float(row["total_rounds_std"], 0),
                )
            )
        lines.append("")

    lines.append("## Output Diff vs softmax64_gelu64")
    lines.append("")
    lines.append("| Network | Candidate | Run | Global Max Diff | Global Mean Diff | Global RMSE | Allclose |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | --- |")
    for row in diff_rows:
        lines.append(
            "| {network} | {candidate} | {run_id} | {max_diff} | {mean_diff} | {rmse} | {allclose} |".format(
                network=row["network"],
                candidate=row["candidate_config"],
                run_id=row["run_id"],
                max_diff=_format_float(row["global_max_abs_diff"], 6),
                mean_diff=_format_float(row["global_mean_abs_diff"], 6),
                rmse=_format_float(row["global_rmse"], 6),
                allclose=row["allclose"],
            )
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize proof-aligned compare32 e2e runs.")
    parser.add_argument("--e2e-root", type=Path, required=True)
    parser.add_argument("--summary-dir", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.summary_dir.mkdir(parents=True, exist_ok=True)

    records = _collect_records(args.e2e_root)
    summary_rows = _aggregate(records)
    diff_rows = _compare_outputs(records, args.atol, args.rtol)

    per_run_csv = args.summary_dir / "per_run.csv"
    mean_std_csv = args.summary_dir / "mean_std.csv"
    output_diff_csv = args.summary_dir / "output_diff.csv"
    summary_md = args.summary_dir / "e2e_compare32.md"
    summary_json = args.summary_dir / "summary.json"

    _write_csv(per_run_csv, records)
    _write_csv(mean_std_csv, summary_rows)
    _write_csv(output_diff_csv, diff_rows)
    summary_md.write_text(_build_markdown(summary_rows, diff_rows), encoding="utf-8")

    payload = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "e2e_root": str(args.e2e_root),
        "per_run": records,
        "by_config": summary_rows,
        "output_diff": diff_rows,
        "comparison_tolerance": {"atol": args.atol, "rtol": args.rtol},
    }
    with open(summary_json, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print(f"Wrote {per_run_csv}")
    print(f"Wrote {mean_std_csv}")
    print(f"Wrote {output_diff_csv}")
    print(f"Wrote {summary_md}")
    print(f"Wrote {summary_json}")


if __name__ == "__main__":
    main()
