#!/usr/bin/env python3

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SHAFT_ROOT = REPO_ROOT / "SHAFT"
IMAGE_ROOT = SHAFT_ROOT / "examples" / "image-classification"
BASE_TEST_CODE_ROOT = REPO_ROOT / "PRECISE" / "Test" / "code"

for entry in (IMAGE_ROOT, SHAFT_ROOT, BASE_TEST_CODE_ROOT):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import run_image_classification_private as base_mod  # type: ignore


def _rank_is_writer() -> bool:
    return os.environ.get("RANK") in (None, "", "0")


def _write_operator_only_report(payload: dict) -> None:
    report_path = os.environ.get("MPCA_OPERATOR_ONLY_REPORT_PATH")
    if not report_path or not _rank_is_writer():
        return
    output_path = Path(report_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _patched_main():
    import crypten as ct
    import torch
    from transformers import AutoConfig, AutoModelForImageClassification

    args = base_mod.parse_args()
    config = AutoConfig.from_pretrained(
        args.model_name_or_path,
        num_labels=1000,
        finetuning_task="image-classification",
    )
    model = AutoModelForImageClassification.from_pretrained(
        args.model_name_or_path,
        from_tf=bool(".ckpt" in args.model_name_or_path),
        config=config,
    )

    device = "cuda"
    ct.init()

    dummy_input = torch.rand([1, 3, 224, 224])
    private_model = ct.nn.from_pytorch(model, dummy_input).encrypt().to(device)

    model.eval()
    for _ in range(args.max_eval_samples):
        input_tensor = torch.rand([1, 3, 224, 224], device=device)
        input_enc = ct.cryptensor(input_tensor).to(device)
        before = ct.comm.get().get_communication_stats()
        start = time.perf_counter()
        with ct.no_grad():
            private_model(input_enc)
        runtime_seconds = time.perf_counter() - start
        after = ct.comm.get().get_communication_stats()
        payload = {
            "runtime_seconds": float(runtime_seconds),
            "comm_bytes": int(after.get("bytes", 0) - before.get("bytes", 0)),
            "comm_rounds": int(after.get("rounds", 0) - before.get("rounds", 0)),
        }
        _write_operator_only_report(payload)


if __name__ == "__main__":
    args = base_mod.parse_args()
    if args.comp:
        from crypten.config import cfg

        with cfg.temp_override({"cost.estimate_cost": True, "cost.estimate_mode": "comp"}):
            _patched_main()
    else:
        from multiprocess_launcher import MultiProcessLauncher

        launcher = MultiProcessLauncher(2, _patched_main)
        launcher.start()
        launcher.join()
        launcher.terminate()
