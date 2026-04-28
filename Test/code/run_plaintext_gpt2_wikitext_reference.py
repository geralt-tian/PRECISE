#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from approx_sensitivity_common import ensure_dir, load_json, set_global_seed, write_json
from gpt2_task_common import compute_causal_lm_nll, load_gpt2_model_and_tokenizer, load_wikitext_blocks
from plaintext_approx_runtime import PlaintextOperatorTap, patched_plaintext_approximations


RUNNER_BACKEND = "plaintext_reference_exact_wikitext_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_json(args.manifest)
    output_dir = ensure_dir(args.output_dir)
    operator_ref_dir = ensure_dir(output_dir / "operator_reference")

    set_global_seed(args.seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    losses: List[float] = []
    token_counts: List[int] = []
    sample_records: List[Dict[str, object]] = []
    tap = PlaintextOperatorTap.record(operator_ref_dir)
    start_time = time.time()

    with patched_plaintext_approximations(softmax_method="ideal", gelu_method="ideal", tap=tap):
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
                sample_records.append(
                    {
                        "sample_id": sample_id,
                        "source_index": int(entry["source_index"]),
                        "token_count": token_count,
                        "nll_sum": nll_sum,
                    }
                )

    tap.finalize(extra={"task_id": manifest["task_id"], "config_id": "P0", "runner_backend": RUNNER_BACKEND})

    total_nll = float(sum(losses))
    total_tokens = int(sum(token_counts))
    perplexity = float(math.exp(total_nll / max(total_tokens, 1)))

    np.save(output_dir / "nll_sums.npy", np.asarray(losses, dtype=np.float64))
    np.save(output_dir / "token_counts.npy", np.asarray(token_counts, dtype=np.int64))

    summary = {
        "task_id": manifest["task_id"],
        "config_id": "P0",
        "seed": int(args.seed),
        "sample_count": len(losses),
        "total_tokens": total_tokens,
        "total_nll": total_nll,
        "perplexity": perplexity,
        "runtime_seconds": float(time.time() - start_time),
        "model_name_or_path": manifest["model_name_or_path"],
        "manifest": str(Path(args.manifest).resolve()),
        "operator_reference_dir": str(operator_ref_dir.resolve()),
        "nll_sums_path": str((output_dir / "nll_sums.npy").resolve()),
        "token_counts_path": str((output_dir / "token_counts.npy").resolve()),
        "runner_backend": RUNNER_BACKEND,
        "samples": sample_records,
    }
    write_json(output_dir / "reference_summary.json", summary)


if __name__ == "__main__":
    main()
