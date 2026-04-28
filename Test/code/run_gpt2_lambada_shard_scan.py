#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path


CONFIGS = [
    ("shaft", "ode", "fourier"),
    ("ours_rk8", "rk2", "rk8"),
    ("ours_degree14", "rk2", "degree14"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--num-shards", type=int, default=8)
    parser.add_argument("--shard-size", type=int, default=64)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--softmax-ode-iter", type=int, default=32)
    parser.add_argument("--softmax-rk2-iter", type=int, default=32)
    return parser.parse_args()


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _run(cmd: list[str], cwd: Path) -> None:
    subprocess.run(cmd, cwd=str(cwd), check=True)


def _mean(values: list[float]) -> float:
    return float(statistics.mean(values)) if values else 0.0


def _std(values: list[float]) -> float:
    return float(statistics.pstdev(values)) if len(values) > 1 else 0.0


def _aggregate_reference(rows: list[dict], args: argparse.Namespace) -> dict:
    accuracies = [float(row["accuracy"]) for row in rows]
    sample_count = sum(int(row["sample_count"]) for row in rows)
    return {
        "task_id": "gpt2_lambada",
        "config_id": "P0",
        "seed": int(args.seed),
        "sample_count": int(sample_count),
        "shard_count": int(args.num_shards),
        "shard_size": int(args.shard_size),
        "start_index": int(args.start_index),
        "accuracy": _mean(accuracies),
        "accuracy_mean": _mean(accuracies),
        "accuracy_std": _std(accuracies),
        "accuracy_min": float(min(accuracies)),
        "accuracy_max": float(max(accuracies)),
        "runtime_seconds": float(sum(float(row.get("runtime_seconds", 0.0)) for row in rows)),
        "runner_backend": "plaintext_lambada_shard_reference_aggregate_v1",
        "source_runner_backend": rows[0].get("runner_backend"),
        "shards": rows,
    }


def _aggregate_config(
    config_id: str,
    softmax_method: str,
    gelu_method: str,
    rows: list[dict],
    args: argparse.Namespace,
) -> dict:
    accuracies = [float(row["accuracy"]) for row in rows]
    accuracy_drops = [float(row["accuracy_drop_vs_P0"]) for row in rows]
    operator_errors = [float(row["operator_error"]) for row in rows if row.get("operator_error") is not None]
    payload = {
        "task_id": "gpt2_lambada",
        "config_id": config_id,
        "seed": int(args.seed),
        "sample_count": int(sum(int(row["sample_count"]) for row in rows)),
        "shard_count": int(args.num_shards),
        "shard_size": int(args.shard_size),
        "start_index": int(args.start_index),
        "accuracy": _mean(accuracies),
        "accuracy_mean": _mean(accuracies),
        "accuracy_std": _std(accuracies),
        "accuracy_min": float(min(accuracies)),
        "accuracy_max": float(max(accuracies)),
        "accuracy_drop_vs_P0": _mean(accuracy_drops),
        "accuracy_drop_vs_P0_mean": _mean(accuracy_drops),
        "accuracy_drop_vs_P0_std": _std(accuracy_drops),
        "runtime_seconds": float(sum(float(row.get("runtime_seconds", 0.0)) for row in rows)),
        "softmax_method": softmax_method,
        "gelu_method": gelu_method,
        "softmax_ode_iter_num": int(args.softmax_ode_iter),
        "softmax_rk2_iter_num": int(args.softmax_rk2_iter),
        "runner_backend": "plaintext_lambada_shard_aggregate_v1",
        "source_runner_backend": rows[0].get("runner_backend"),
        "reference_backend": rows[0].get("reference_backend"),
        "shards": rows,
    }
    if operator_errors:
        payload["operator_error"] = _mean(operator_errors)
        payload["operator_error_mean"] = _mean(operator_errors)
        payload["operator_error_std"] = _std(operator_errors)
    return payload


def main() -> None:
    args = parse_args()
    code_dir = Path(__file__).resolve().parent
    reference_root = args.reference_root.resolve()
    run_root = args.run_root.resolve()
    reference_root.mkdir(parents=True, exist_ok=True)
    run_root.mkdir(parents=True, exist_ok=True)

    base_manifest = _load_json(args.base_manifest)
    base_manifest["task_id"] = "gpt2_lambada"

    reference_rows: list[dict] = []
    config_rows: dict[str, list[dict]] = {config_id: [] for config_id, _, _ in CONFIGS}

    for shard_id in range(args.num_shards):
        shard_start = args.start_index + shard_id * args.shard_size
        indices = list(range(shard_start, shard_start + args.shard_size))
        manifest = dict(base_manifest)
        manifest["indices"] = indices
        manifest["operator_indices"] = indices

        shard_name = f"shard_{shard_id:02d}_{shard_start:05d}_{indices[-1]:05d}"
        shard_reference_dir = reference_root / "shards" / shard_name
        manifest_path = shard_reference_dir / "manifest.json"
        _write_json(manifest_path, manifest)

        _run(
            [
                sys.executable,
                str(code_dir / "run_plaintext_gpt2_reference.py"),
                "--manifest",
                str(manifest_path),
                "--output_dir",
                str(shard_reference_dir),
                "--seed",
                str(args.seed),
                "--device",
                args.device,
            ],
            cwd=code_dir,
        )

        reference_summary = _load_json(shard_reference_dir / "reference_summary.json")
        reference_rows.append(
            {
                "shard": shard_name,
                "start_index": int(shard_start),
                "end_index": int(indices[-1]),
                "sample_count": int(reference_summary["sample_count"]),
                "accuracy": float(reference_summary["accuracy"]),
                "runtime_seconds": float(reference_summary.get("runtime_seconds", 0.0)),
                "runner_backend": reference_summary.get("runner_backend"),
            }
        )

        for config_id, softmax_method, gelu_method in CONFIGS:
            shard_run_dir = run_root / "shards" / shard_name / config_id
            _run(
                [
                    sys.executable,
                    str(code_dir / "run_plaintext_gpt2_task.py"),
                    "--manifest",
                    str(manifest_path),
                    "--reference_dir",
                    str(shard_reference_dir),
                    "--output_dir",
                    str(shard_run_dir),
                    "--config_id",
                    config_id,
                    "--softmax_method",
                    softmax_method,
                    "--gelu_method",
                    gelu_method,
                    "--softmax_ode_iter",
                    str(args.softmax_ode_iter),
                    "--softmax_rk2_iter",
                    str(args.softmax_rk2_iter),
                    "--seed",
                    str(args.seed),
                    "--device",
                    args.device,
                ],
                cwd=code_dir,
            )
            result = _load_json(shard_run_dir / "result.json")
            config_rows[config_id].append(
                {
                    "shard": shard_name,
                    "start_index": int(shard_start),
                    "end_index": int(indices[-1]),
                    "sample_count": int(result["sample_count"]),
                    "accuracy": float(result["accuracy"]),
                    "accuracy_drop_vs_P0": float(result["accuracy_drop_vs_P0"]),
                    "operator_error": None if result.get("operator_error") is None else float(result["operator_error"]),
                    "runtime_seconds": float(result.get("runtime_seconds", 0.0)),
                    "runner_backend": result.get("runner_backend"),
                    "reference_backend": result.get("reference_backend"),
                }
            )

    reference_summary = _aggregate_reference(reference_rows, args)
    _write_json(reference_root / "reference_summary.json", reference_summary)

    aggregate_configs = {}
    for config_id, softmax_method, gelu_method in CONFIGS:
        rows = config_rows[config_id]
        aggregate_result = _aggregate_config(config_id, softmax_method, gelu_method, rows, args)
        aggregate_configs[config_id] = aggregate_result
        _write_json(run_root / config_id / "result.json", aggregate_result)

    _write_json(
        run_root / "shard_summary.json",
        {
            "task_id": "gpt2_lambada",
            "reference": reference_summary,
            "configs": aggregate_configs,
            "num_shards": int(args.num_shards),
            "shard_size": int(args.shard_size),
            "start_index": int(args.start_index),
        },
    )


if __name__ == "__main__":
    main()
