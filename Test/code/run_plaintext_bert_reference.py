#!/usr/bin/env python3

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from approx_sensitivity_common import (
    accuracy_from_predictions,
    ensure_dir,
    load_json,
    set_global_seed,
    write_json,
)
from bert_task_common import (
    batch_to_device,
    get_sample_id,
    get_source_index,
    load_glue_eval_components,
)
from plaintext_approx_runtime import PlaintextOperatorTap, patched_plaintext_approximations


RUNNER_BACKEND = "plaintext_reference_exact_v2"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_size", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_json(args.manifest)
    output_dir = ensure_dir(args.output_dir)
    operator_ref_dir = ensure_dir(output_dir / "operator_reference")

    set_global_seed(args.seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    operator_sample_ids = set(f"sample_{int(index):05d}" for index in manifest.get("operator_indices", []))

    predictions: List[int] = []
    labels: List[int] = []
    logits_list: List[np.ndarray] = []
    sample_records: List[Dict[str, object]] = []
    tap = PlaintextOperatorTap.record(operator_ref_dir)

    start_time = time.time()
    with patched_plaintext_approximations(softmax_method="ideal", gelu_method="ideal", tap=tap):
        components = load_glue_eval_components(manifest, batch_size=args.batch_size)
        model = components["model"].to(device)
        dataloader = components["dataloader"]

        with torch.no_grad():
            for batch in dataloader:
                sample_id = get_sample_id(batch)
                source_index = get_source_index(batch)
                tap.set_sample_key(sample_id if sample_id in operator_sample_ids else None)

                batch = batch_to_device(batch, device)
                model_inputs = {
                    "input_ids": batch["input_ids"],
                    "attention_mask": batch["attention_mask"],
                    "labels": batch["labels"],
                }
                if "token_type_ids" in batch:
                    model_inputs["token_type_ids"] = batch["token_type_ids"]

                outputs = model(**model_inputs, output_attentions=False, return_dict=True)
                tap.set_sample_key(None)

                logits = outputs.logits.detach().cpu()
                prediction = int(logits.argmax(dim=-1).item())
                label = int(batch["labels"].detach().cpu().item())

                predictions.append(prediction)
                labels.append(label)
                logits_list.append(logits.numpy())
                sample_records.append(
                    {
                        "sample_id": sample_id,
                        "source_index": source_index,
                        "prediction": prediction,
                        "label": label,
                    }
                )

    tap.finalize(extra={"task_id": manifest["task_id"], "config_id": "P0", "runner_backend": RUNNER_BACKEND})

    accuracy = accuracy_from_predictions(predictions, labels)
    runtime_seconds = time.time() - start_time

    np.save(output_dir / "predictions.npy", np.asarray(predictions, dtype=np.int64))
    np.save(output_dir / "labels.npy", np.asarray(labels, dtype=np.int64))
    np.save(output_dir / "logits.npy", np.concatenate(logits_list, axis=0))

    summary = {
        "task_id": manifest["task_id"],
        "config_id": "P0",
        "seed": int(args.seed),
        "sample_count": len(predictions),
        "accuracy": float(accuracy),
        "runtime_seconds": float(runtime_seconds),
        "model_name_or_path": manifest["model_name_or_path"],
        "manifest": str(Path(args.manifest).resolve()),
        "operator_reference_dir": str(operator_ref_dir.resolve()),
        "predictions_path": str((output_dir / "predictions.npy").resolve()),
        "labels_path": str((output_dir / "labels.npy").resolve()),
        "logits_path": str((output_dir / "logits.npy").resolve()),
        "runner_backend": RUNNER_BACKEND,
        "samples": sample_records,
    }
    write_json(output_dir / "reference_summary.json", summary)


if __name__ == "__main__":
    main()
