#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import torch


REQUIRED_FIELDS = ("means", "scales", "quats", "sh0", "shN", "opacities")


def _to_tensor(value: object) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().to(torch.float64)
    return torch.as_tensor(value, dtype=torch.float64)


def _field_stats(reference: torch.Tensor, candidate: torch.Tensor, atol: float, rtol: float) -> Dict[str, object]:
    if reference.shape != candidate.shape:
        raise ValueError(f"shape mismatch: {tuple(reference.shape)} vs {tuple(candidate.shape)}")
    diff = (candidate - reference).abs()
    squared = (candidate - reference) ** 2
    return {
        "shape": list(reference.shape),
        "numel": int(reference.numel()),
        "max_abs_diff": float(diff.max().item()) if diff.numel() else 0.0,
        "mean_abs_diff": float(diff.mean().item()) if diff.numel() else 0.0,
        "rmse": float(torch.sqrt(squared.mean()).item()) if squared.numel() else 0.0,
        "allclose": bool(torch.allclose(reference, candidate, atol=atol, rtol=rtol)),
    }


def compare_payloads(
    reference_payload: Dict[str, object],
    candidate_payload: Dict[str, object],
    *,
    atol: float = 1e-6,
    rtol: float = 0.0,
) -> Dict[str, object]:
    fields = {}
    global_max_abs_diff = 0.0
    global_mean_abs_diff = 0.0
    global_rmse = 0.0
    allclose = True

    for field in REQUIRED_FIELDS:
        if field not in reference_payload:
            raise KeyError(f"missing field in reference payload: {field}")
        if field not in candidate_payload:
            raise KeyError(f"missing field in candidate payload: {field}")
        stats = _field_stats(_to_tensor(reference_payload[field]), _to_tensor(candidate_payload[field]), atol, rtol)
        fields[field] = stats
        global_max_abs_diff = max(global_max_abs_diff, stats["max_abs_diff"])
        global_mean_abs_diff = max(global_mean_abs_diff, stats["mean_abs_diff"])
        global_rmse = max(global_rmse, stats["rmse"])
        allclose = allclose and bool(stats["allclose"])

    return {
        "required_fields": list(REQUIRED_FIELDS),
        "atol": float(atol),
        "rtol": float(rtol),
        "global": {
            "max_abs_diff": float(global_max_abs_diff),
            "mean_abs_diff": float(global_mean_abs_diff),
            "rmse": float(global_rmse),
            "allclose": bool(allclose),
        },
        "fields": fields,
    }


def compare_files(reference_path: Path, candidate_path: Path, *, atol: float = 1e-6, rtol: float = 0.0) -> Dict[str, object]:
    reference_payload = torch.load(reference_path, map_location="cpu")
    candidate_payload = torch.load(candidate_path, map_location="cpu")
    result = compare_payloads(reference_payload, candidate_payload, atol=atol, rtol=rtol)
    result["reference_path"] = str(reference_path)
    result["candidate_path"] = str(candidate_path)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare two final_outputs.pt payloads.")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=0.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = compare_files(args.reference, args.candidate, atol=args.atol, rtol=args.rtol)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
