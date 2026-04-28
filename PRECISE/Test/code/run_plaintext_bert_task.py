#!/usr/bin/env python3

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List

import numpy as np
import torch

from approx_sensitivity_common import (
    build_result_payload,
    classification_task_degradation,
    flip_rate,
    load_json,
    sensitivity,
    write_json,
)
from bert_task_common import batch_to_device, get_sample_id, load_glue_eval_components
from plaintext_approx_runtime import PlaintextOperatorTap, patched_plaintext_approximations


RUNNER_BACKEND = "plaintext_approx_runner_v1"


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
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_size", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = load_json(args.manifest)
    reference_dir = Path(args.reference_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    reference_summary = load_json(reference_dir / "reference_summary.json")
    reference_predictions = np.load(reference_dir / "predictions.npy")
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    operator_sample_ids = set(f"sample_{int(index):05d}" for index in manifest.get("operator_indices", []))

    predictions: List[int] = []
    labels: List[int] = []
    logits_list: List[np.ndarray] = []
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
        tap=tap,
    ):
        components = load_glue_eval_components(manifest, batch_size=args.batch_size)
        model = components["model"].to(device)
        dataloader = components["dataloader"]

        with torch.no_grad():
            for batch in dataloader:
                sample_id = get_sample_id(batch)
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
                predictions.append(int(logits.argmax(dim=-1).item()))
                labels.append(int(batch["labels"].detach().cpu().item()))
                logits_list.append(logits.numpy())

    operator_metrics = tap.finalize(
        extra={
            "task_id": manifest["task_id"],
            "config_id": args.config_id,
            "softmax_method": args.softmax_method,
            "gelu_method": args.gelu_method,
            "softmax_ode_iter_num": int(args.softmax_ode_iter),
            "softmax_rk2_iter_num": int(args.softmax_rk2_iter),
            "runner_backend": RUNNER_BACKEND,
        }
    )

    accuracy = float(sum(int(pred == label) for pred, label in zip(predictions, labels)) / max(len(labels), 1))
    reference_accuracy = float(reference_summary["accuracy"])
    accuracy_drop_vs_p0 = float(reference_accuracy - accuracy)
    flip_rate_vs_p0 = flip_rate(predictions, reference_predictions.tolist())
    task_deg = classification_task_degradation(accuracy, float(reference_summary["accuracy"]))
    sensitivity_value = sensitivity(task_deg, float(operator_metrics["operator_error"]))

    np.save(output_dir / "predictions.npy", np.asarray(predictions, dtype=np.int64))
    np.save(output_dir / "labels.npy", np.asarray(labels, dtype=np.int64))
    np.save(output_dir / "logits.npy", np.concatenate(logits_list, axis=0))

    result_payload = build_result_payload(
        task_id=str(manifest["task_id"]),
        config_id=args.config_id,
        seed=args.seed,
        sample_count=len(predictions),
        task_metrics={
            "accuracy": float(accuracy),
            "accuracy_drop_vs_P0": float(accuracy_drop_vs_p0),
            "flip_rate_vs_P0": float(flip_rate_vs_p0),
            "task_deg": float(task_deg),
            "sensitivity": float(sensitivity_value),
            "softmax_method": args.softmax_method,
            "gelu_method": args.gelu_method,
            "softmax_ode_iter_num": int(args.softmax_ode_iter),
            "softmax_rk2_iter_num": int(args.softmax_rk2_iter),
            "runner_backend": RUNNER_BACKEND,
        },
        operator_metrics=operator_metrics,
        runtime_seconds=time.time() - start_time,
    )
    write_json(output_dir / "result.json", result_payload)


if __name__ == "__main__":
    main()
