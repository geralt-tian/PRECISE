#!/usr/bin/env python3
import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev


MB = 1024 * 1024
CONFIG_ORDER = [
    "softmax32_gelu32",
    "softmax64_gelu32",
    "softmax32_gelu64",
    "softmax64_gelu64",
]
CORE_FIELDS = [
    "online_comm_mb",
    "offline_comm_mb",
    "total_time_s",
    "total_comm_mb",
    "total_rounds",
]


def load_stats(stats_path: Path):
    with open(stats_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_record(config_name: str, run_dir: Path):
    stats = load_stats(run_dir / "stats.json")
    perf = stats["performance_summary"]
    exp = stats["experiment_config"]

    run_id = int(run_dir.name.split("_")[1])
    return {
        "config": config_name,
        "run_id": run_id,
        "softmax_compare_bitwidth": int(exp["softmax_rk2_compare_bitwidth"]),
        "gelu_compare_bitwidth": int(exp["gelu_rk8_compare_bitwidth"]),
        "online_comm_mb": perf["online_comm_bytes"] / MB,
        "offline_comm_mb": perf["offline_comm_bytes"] / MB,
        "total_time_s": float(perf["total_time_seconds"]),
        "total_comm_mb": perf["total_comm_bytes"] / MB,
        "total_rounds": int(perf["total_comm_rounds"]),
        "online_comm_rounds": int(perf["online_comm_rounds"]),
        "offline_comm_rounds": int(perf["offline_comm_rounds"]),
        "stats_path": str(run_dir / "stats.json"),
        "run_log_path": str(run_dir / "run.log"),
    }


def collect_records(formal_root: Path, max_runs_per_config=None):
    records = []
    for config_name in CONFIG_ORDER:
        config_dir = formal_root / config_name
        if not config_dir.exists():
            raise FileNotFoundError(f"Missing config directory: {config_dir}")

        run_dirs = sorted(
            (path for path in config_dir.iterdir() if path.is_dir() and path.name.startswith("run_")),
            key=lambda path: path.name,
        )
        if max_runs_per_config is not None:
            run_dirs = run_dirs[:max_runs_per_config]
        if not run_dirs:
            raise ValueError(f"No matching run directories found under {config_dir}")

        for run_dir in run_dirs:
            stats_path = run_dir / "stats.json"
            if not stats_path.exists():
                raise FileNotFoundError(f"Missing stats.json: {stats_path}")
            records.append(build_record(config_name, run_dir))
    return records


def compute_metric_summary(values):
    return {
        "mean": mean(values),
        "std": stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def aggregate_by_config(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[record["config"]].append(record)

    summary = {}
    for config_name in CONFIG_ORDER:
        config_records = sorted(grouped[config_name], key=lambda item: item["run_id"])
        config_summary = {
            "run_count": len(config_records),
            "softmax_compare_bitwidth": config_records[0]["softmax_compare_bitwidth"],
            "gelu_compare_bitwidth": config_records[0]["gelu_compare_bitwidth"],
        }
        for field in CORE_FIELDS:
            stats = compute_metric_summary([record[field] for record in config_records])
            config_summary[field] = stats
        summary[config_name] = config_summary
    return summary


def build_comparison(by_config, left_key, right_key):
    comparison = {
        "left": left_key,
        "right": right_key,
        "metrics": {},
    }
    for field in CORE_FIELDS:
        left_mean = by_config[left_key][field]["mean"]
        right_mean = by_config[right_key][field]["mean"]
        delta = right_mean - left_mean
        delta_pct = (delta / left_mean * 100.0) if left_mean else 0.0
        comparison["metrics"][field] = {
            "left_mean": left_mean,
            "right_mean": right_mean,
            "delta": delta,
            "delta_pct": delta_pct,
        }
    return comparison


def build_interaction(by_config):
    interaction = {"metrics": {}}
    for field in CORE_FIELDS:
        softmax_effect_at_gelu32 = (
            by_config["softmax64_gelu32"][field]["mean"] -
            by_config["softmax32_gelu32"][field]["mean"]
        )
        softmax_effect_at_gelu64 = (
            by_config["softmax64_gelu64"][field]["mean"] -
            by_config["softmax32_gelu64"][field]["mean"]
        )
        interaction["metrics"][field] = {
            "softmax_effect_at_gelu32": softmax_effect_at_gelu32,
            "softmax_effect_at_gelu64": softmax_effect_at_gelu64,
            "interaction_delta": softmax_effect_at_gelu64 - softmax_effect_at_gelu32,
        }
    return interaction


def choose_stronger_effect(softmax_cmp, gelu_cmp, metric):
    softmax_effect = abs(softmax_cmp["metrics"][metric]["delta_pct"])
    gelu_effect = abs(gelu_cmp["metrics"][metric]["delta_pct"])
    if abs(softmax_effect - gelu_effect) < 1e-9:
        return "Softmax and GELU compare bitwidths have similar effects on this metric."
    if softmax_effect > gelu_effect:
        return f"Softmax compare bitwidth has a larger effect on {metric}."
    return f"GELU compare bitwidth has a larger effect on {metric}."


def write_csv(path: Path, fieldnames, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_summary_mean_std_rows(by_config):
    rows = []
    for config_name in CONFIG_ORDER:
        summary = by_config[config_name]
        row = {
            "config": config_name,
            "softmax_compare_bitwidth": summary["softmax_compare_bitwidth"],
            "gelu_compare_bitwidth": summary["gelu_compare_bitwidth"],
            "run_count": summary["run_count"],
        }
        for field in CORE_FIELDS:
            row[f"{field}_mean"] = summary[field]["mean"]
            row[f"{field}_std"] = summary[field]["std"]
            row[f"{field}_min"] = summary[field]["min"]
            row[f"{field}_max"] = summary[field]["max"]
        rows.append(row)
    return rows


def format_value(value, digits=2):
    if value != 0 and abs(value) < 0.01:
        return f"{value:.6f}"
    return f"{value:.{digits}f}"


def build_markdown(by_config, comparisons, interaction):
    lines = []
    lines.append("# Compare-Bitwidth Experiment Summary")
    lines.append("")
    lines.append(f"Generated at: {datetime.utcnow().isoformat()}Z")
    lines.append("")
    lines.append("## Mean ± Std by Config")
    lines.append("")
    lines.append("| Config | Online Comm (MB) | Offline Comm (MB) | Total Time (s) | Total Comm (MB) | Total Rounds |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for config_name in CONFIG_ORDER:
        summary = by_config[config_name]
        lines.append(
            "| {config} | {online} ± {online_std} | {offline} ± {offline_std} | {time} ± {time_std} | {total_comm} ± {total_comm_std} | {rounds} ± {rounds_std} |".format(
                config=config_name,
                online=format_value(summary["online_comm_mb"]["mean"]),
                online_std=format_value(summary["online_comm_mb"]["std"]),
                offline=format_value(summary["offline_comm_mb"]["mean"]),
                offline_std=format_value(summary["offline_comm_mb"]["std"]),
                time=format_value(summary["total_time_s"]["mean"]),
                time_std=format_value(summary["total_time_s"]["std"]),
                total_comm=format_value(summary["total_comm_mb"]["mean"]),
                total_comm_std=format_value(summary["total_comm_mb"]["std"]),
                rounds=format_value(summary["total_rounds"]["mean"], digits=0),
                rounds_std=format_value(summary["total_rounds"]["std"]),
            )
        )
    lines.append("")

    lines.append("## Softmax32 vs Softmax64 (GELU32 Fixed)")
    lines.append("")
    lines.append("| Metric | softmax32_gelu32 | softmax64_gelu32 | Delta | Delta % |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    softmax_cmp = comparisons["softmax_gelu32"]
    for field in CORE_FIELDS:
        metric = softmax_cmp["metrics"][field]
        lines.append(
            f"| {field} | {format_value(metric['left_mean'])} | {format_value(metric['right_mean'])} | {format_value(metric['delta'])} | {format_value(metric['delta_pct'])}% |"
        )
    lines.append("")

    lines.append("## GELU32 vs GELU64 (Softmax32 Fixed)")
    lines.append("")
    lines.append("| Metric | softmax32_gelu32 | softmax32_gelu64 | Delta | Delta % |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    gelu_cmp = comparisons["gelu_softmax32"]
    for field in CORE_FIELDS:
        metric = gelu_cmp["metrics"][field]
        lines.append(
            f"| {field} | {format_value(metric['left_mean'])} | {format_value(metric['right_mean'])} | {format_value(metric['delta'])} | {format_value(metric['delta_pct'])}% |"
        )
    lines.append("")

    lines.append("## Interaction Check")
    lines.append("")
    lines.append("| Metric | Softmax Effect @ GELU32 | Softmax Effect @ GELU64 | Interaction Delta |")
    lines.append("| --- | ---: | ---: | ---: |")
    for field in CORE_FIELDS:
        metric = interaction["metrics"][field]
        lines.append(
            f"| {field} | {format_value(metric['softmax_effect_at_gelu32'])} | {format_value(metric['softmax_effect_at_gelu64'])} | {format_value(metric['interaction_delta'])} |"
        )
    lines.append("")

    lines.append("## Conclusion")
    lines.append("")
    lines.append(f"- {choose_stronger_effect(softmax_cmp, gelu_cmp, 'total_comm_mb')}")
    lines.append(f"- {choose_stronger_effect(softmax_cmp, gelu_cmp, 'total_time_s')}")
    lines.append(
        "- If `interaction_delta` deviates noticeably from 0, the effect of softmax compare bitwidth changes with GELU compare bitwidth."
    )
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Summarize compare-bitwidth experiment results")
    parser.add_argument("--formal_root", type=Path, required=True)
    parser.add_argument("--summary_dir", type=Path, required=True)
    parser.add_argument("--max-runs-per-config", type=int, default=None)
    args = parser.parse_args()

    args.summary_dir.mkdir(parents=True, exist_ok=True)

    if args.max_runs_per_config is not None and args.max_runs_per_config < 1:
        raise ValueError("--max-runs-per-config must be >= 1")

    records = collect_records(args.formal_root, args.max_runs_per_config)
    records = sorted(records, key=lambda item: (CONFIG_ORDER.index(item["config"]), item["run_id"]))
    by_config = aggregate_by_config(records)

    comparisons = {
        "softmax_gelu32": build_comparison(by_config, "softmax32_gelu32", "softmax64_gelu32"),
        "gelu_softmax32": build_comparison(by_config, "softmax32_gelu32", "softmax32_gelu64"),
    }
    interaction = build_interaction(by_config)

    per_run_csv = args.summary_dir / "per_run_summary.csv"
    summary_csv = args.summary_dir / "summary_mean_std.csv"
    summary_json = args.summary_dir / "summary.json"
    summary_md = args.summary_dir / "summary.md"

    write_csv(
        per_run_csv,
        [
            "config",
            "run_id",
            "softmax_compare_bitwidth",
            "gelu_compare_bitwidth",
            "online_comm_mb",
            "offline_comm_mb",
            "total_time_s",
            "total_comm_mb",
            "total_rounds",
            "online_comm_rounds",
            "offline_comm_rounds",
            "stats_path",
            "run_log_path",
        ],
        records,
    )

    summary_rows = build_summary_mean_std_rows(by_config)
    write_csv(summary_csv, summary_rows[0].keys(), summary_rows)

    summary_payload = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "expected_run_count": (
            len(CONFIG_ORDER) * args.max_runs_per_config
            if args.max_runs_per_config is not None
            else len(records)
        ),
        "actual_run_count": len(records),
        "max_runs_per_config": args.max_runs_per_config,
        "per_run": records,
        "by_config": by_config,
        "comparisons": comparisons,
        "interaction": interaction,
    }
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    summary_md.write_text(build_markdown(by_config, comparisons, interaction), encoding="utf-8")

    print(f"Wrote {per_run_csv}")
    print(f"Wrote {summary_csv}")
    print(f"Wrote {summary_json}")
    print(f"Wrote {summary_md}")


if __name__ == "__main__":
    main()
