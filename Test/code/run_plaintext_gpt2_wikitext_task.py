#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from approx_sensitivity_common import build_result_payload, load_json, write_json
from gpt2_task_common import (
    compute_causal_lm_nll,
    load_gpt2_model_and_tokenizer,
    load_wikitext_blocks,
)
from plaintext_approx_runtime import PlaintextOperatorTap, patched_plaintext_approximations


RUNNER_BACKEND = "plaintext_approx_runner_wikitext_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--reference_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--config_id", type=str, required=True)
    parser.add_argument("--softmax_method", type=str, required=True)
    parser.add_argument("--gelu_method", type=str, required=True)
    parser.add_argument("--softmax_ode_iter", type=int, default=32)
    parser.add_argument("--softmax_rk2_iter", type=int, default=32)
    parser.add_argument("--softmax_clip_upper", type=float, default=12.0)
    parser.add_argument("--softmax_clip_lower", type=float, default=-4.0)
    parser.add_argument("--softmax_public_shift", type=float, default=0.0)
    parser.add_argument("--softmax_apply_max_shift", action="store_true")
    parser.add_argument("--softmax_disable_max_shift", action="store_true")
    parser.add_argument("--softmax_rk2_variant", type=str, default="baseline")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_json(args.manifest)
    reference_dir = Path(args.reference_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    reference_summary = load_json(reference_dir / "reference_summary.json")
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")

    losses: List[float] = []
    token_counts: List[int] = []
    tap = PlaintextOperatorTap.compare(
        reference_dir=reference_dir / "operator_reference",
        report_path=output_dir / "operator_metrics.json",
        strict=True,
    )

    start_time = time.time()
    with patched_plaintext_approximations(
        softmax_method=args.softmax_method,
        gelu_method=args.gelu_method,
        softmax_ode_iter=args.softmax_ode_iter,
        softmax_rk2_iter=args.softmax_rk2_iter,
        softmax_clip_upper=args.softmax_clip_upper,
        softmax_clip_lower=args.softmax_clip_lower,
        softmax_public_shift=args.softmax_public_shift,
        softmax_apply_max_shift=bool(args.softmax_apply_max_shift),
        softmax_disable_max_shift=bool(args.softmax_disable_max_shift),
        softmax_rk2_variant=args.softmax_rk2_variant,
        tap=tap,
    ):
        model, tokenizer = load_gpt2_model_and_tokenizer(manifest, device)
        entries = load_wikitext_blocks(manifest, tokenizer)
        operator_sample_ids = set(
            f"sample_{int(index):05d}" for index in manifest.get("operator_indices", range(len(entries)))
        )

        with torch.no_grad():
            for entry in entries:
                sample_id = str(entry["sample_id"])
                input_ids = torch.tensor([entry["input_token_ids"]], dtype=torch.long, device=device)
                tap.set_sample_key(sample_id if sample_id in operator_sample_ids else None)
                outputs = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False, return_dict=True)
                tap.set_sample_key(None)

                nll_sum, token_count = compute_causal_lm_nll(outputs.logits, input_ids)
                losses.append(nll_sum)
                token_counts.append(token_count)

    operator_metrics = tap.finalize(
        extra={
            "task_id": manifest["task_id"],
            "config_id": args.config_id,
            "softmax_method": args.softmax_method,
            "gelu_method": args.gelu_method,
            "softmax_ode_iter_num": int(args.softmax_ode_iter),
            "softmax_rk2_iter_num": int(args.softmax_rk2_iter),
            "softmax_clip_upper": float(args.softmax_clip_upper),
            "softmax_clip_lower": float(args.softmax_clip_lower),
            "softmax_public_shift": float(args.softmax_public_shift),
            "softmax_apply_max_shift": bool(args.softmax_apply_max_shift),
            "softmax_disable_max_shift": bool(args.softmax_disable_max_shift),
            "softmax_rk2_variant": str(args.softmax_rk2_variant),
            "runner_backend": RUNNER_BACKEND,
        }
    )

    total_nll = float(sum(losses))
    total_tokens = int(sum(token_counts))
    perplexity = float(math.exp(total_nll / max(total_tokens, 1)))
    reference_ppl = float(reference_summary["perplexity"])
    ppl_delta_vs_p0 = float(perplexity - reference_ppl)
    ppl_increase_vs_p0 = float((perplexity - reference_ppl) / max(reference_ppl, 1e-12))

    np.save(output_dir / "nll_sums.npy", np.asarray(losses, dtype=np.float64))
    np.save(output_dir / "token_counts.npy", np.asarray(token_counts, dtype=np.int64))

    result_payload = build_result_payload(
        task_id=str(manifest["task_id"]),
        config_id=args.config_id,
        seed=args.seed,
        sample_count=len(losses),
        task_metrics={
            "perplexity": perplexity,
            "ppl_delta_vs_P0": ppl_delta_vs_p0,
            "ppl_increase_vs_P0": ppl_increase_vs_p0,
            "total_tokens": total_tokens,
            "softmax_method": args.softmax_method,
            "gelu_method": args.gelu_method,
            "softmax_ode_iter_num": int(args.softmax_ode_iter),
            "softmax_rk2_iter_num": int(args.softmax_rk2_iter),
            "softmax_clip_upper": float(args.softmax_clip_upper),
            "softmax_clip_lower": float(args.softmax_clip_lower),
            "softmax_public_shift": float(args.softmax_public_shift),
            "softmax_apply_max_shift": bool(args.softmax_apply_max_shift),
            "softmax_disable_max_shift": bool(args.softmax_disable_max_shift),
            "softmax_rk2_variant": str(args.softmax_rk2_variant),
            "runner_backend": RUNNER_BACKEND,
            "reference_backend": reference_summary.get("runner_backend"),
        },
        operator_metrics=operator_metrics,
        runtime_seconds=time.time() - start_time,
    )
    write_json(output_dir / "result.json", result_payload)


if __name__ == "__main__":
    main()
