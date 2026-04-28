#!/usr/bin/env python3

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from approx_sensitivity_common import ensure_dir, load_json, set_global_seed, write_json
from gpt2_task_common import (
    build_teacher_forced_inputs,
    extract_target_logits,
    load_gpt2_model_and_tokenizer,
    load_lambada_entries,
)
from plaintext_approx_runtime import PlaintextOperatorTap, patched_plaintext_approximations


RUNNER_BACKEND = "plaintext_reference_exact_v1"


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
    predictions: List[int] = []
    labels: List[int] = []
    logits_list: List[np.ndarray] = []
    sample_records: List[Dict[str, object]] = []
    tap = PlaintextOperatorTap.record(operator_ref_dir)
    start_time = time.time()

    with patched_plaintext_approximations(softmax_method="ideal", gelu_method="ideal", tap=tap):
        model, tokenizer = load_gpt2_model_and_tokenizer(manifest, device)
        prompt_entries = load_lambada_entries(manifest, tokenizer)
        operator_sample_ids = set(
            f"sample_{int(index):05d}" for index in manifest.get("operator_indices", range(len(prompt_entries)))
        )

        with torch.no_grad():
            for entry in prompt_entries:
                sample_id = str(entry["sample_id"])
                context_text = str(entry["context_text"])
                target_text = str(entry["target_text"])
                target_token_ids = list(entry["target_token_ids"])
                tap.set_sample_key(sample_id if sample_id in operator_sample_ids else None)
                inputs = build_teacher_forced_inputs(
                    list(entry["context_token_ids"]),
                    target_token_ids,
                    device=device,
                )
                outputs = model(**inputs, use_cache=False, return_dict=True)
                tap.set_sample_key(None)

                target_logits = extract_target_logits(outputs.logits, len(target_token_ids)).detach().cpu()
                predicted_token_ids = target_logits.argmax(dim=-1).squeeze(0).tolist()
                exact_match = int(predicted_token_ids == target_token_ids)
                predictions.append(exact_match)
                labels.append(1)
                logits_list.append(target_logits.numpy())
                sample_records.append(
                    {
                        "sample_id": sample_id,
                        "source_index": int(entry["source_index"]),
                        "context_text": context_text,
                        "target_text": target_text,
                        "target_token_ids": target_token_ids,
                        "predicted_token_ids": predicted_token_ids,
                        "predicted_text": tokenizer.decode(predicted_token_ids),
                        "exact_match": bool(exact_match),
                    }
                )

    tap.finalize(extra={"task_id": manifest["task_id"], "config_id": "P0", "runner_backend": RUNNER_BACKEND})

    np.save(output_dir / "predictions.npy", np.asarray(predictions, dtype=np.int64))
    np.save(output_dir / "labels.npy", np.asarray(labels, dtype=np.int64))
    logits_array = np.empty(len(logits_list), dtype=object)
    logits_array[:] = logits_list
    np.save(output_dir / "logits.npy", logits_array, allow_pickle=True)
    accuracy = float(sum(predictions) / max(len(predictions), 1))

    summary = {
        "task_id": manifest["task_id"],
        "config_id": "P0",
        "seed": int(args.seed),
        "sample_count": len(predictions),
        "runtime_seconds": float(time.time() - start_time),
        "model_name_or_path": manifest["model_name_or_path"],
        "manifest": str(Path(args.manifest).resolve()),
        "operator_reference_dir": str(operator_ref_dir.resolve()),
        "predictions_path": str((output_dir / "predictions.npy").resolve()),
        "labels_path": str((output_dir / "labels.npy").resolve()),
        "logits_path": str((output_dir / "logits.npy").resolve()),
        "accuracy": float(accuracy),
        "runner_backend": RUNNER_BACKEND,
        "samples": sample_records,
    }
    write_json(output_dir / "reference_summary.json", summary)


if __name__ == "__main__":
    main()
