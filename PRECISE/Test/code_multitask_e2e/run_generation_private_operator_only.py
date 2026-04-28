#!/usr/bin/env python3
# coding=utf-8

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SHAFT_ROOT = REPO_ROOT / "SHAFT"
TEXTGEN_ROOT = SHAFT_ROOT / "examples" / "text-generation"
BASE_TEST_CODE_ROOT = REPO_ROOT / "PRECISE" / "Test" / "code"

for entry in (TEXTGEN_ROOT, SHAFT_ROOT, BASE_TEST_CODE_ROOT):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import run_generation_private as base_mod  # type: ignore


def _rank_is_writer() -> bool:
    return os.environ.get("RANK") in (None, "", "0")


def _write_operator_only_report(payload: dict) -> None:
    report_path = os.environ.get("MPCA_OPERATOR_ONLY_REPORT_PATH")
    if not report_path or not _rank_is_writer():
        return
    output_path = Path(report_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


_ORIGINAL_MAIN = base_mod.main


def _patched_main():
    import crypten as ct
    import torch
    from transformers import AutoTokenizer

    args = base_mod.parse_args()
    device = "cuda"
    if args.seed is not None:
        torch.manual_seed(args.seed)

    args.model_type = args.model_type.lower()
    model_class, tokenizer_class = base_mod.MODEL_CLASSES[args.model_type]

    tokenizer = tokenizer_class.from_pretrained(args.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = model_class.from_pretrained(args.model_name_or_path)
    model.to(device)

    if args.fp16:
        model.half()
    max_seq_length = getattr(model.config, "max_position_embeddings", 0)
    args.length = base_mod.adjust_length_to_model(args.length, max_sequence_length=max_seq_length)

    prompt_text = "test" * args.len_data
    requires_preprocessing = args.model_type in base_mod.PREPROCESSING_FUNCTIONS.keys()
    if requires_preprocessing:
        prepare_input = base_mod.PREPROCESSING_FUNCTIONS.get(args.model_type)
        preprocessed_prompt_text = prepare_input(args, model, tokenizer, prompt_text)
        if model.__class__.__name__ in ["TransfoXLLMHeadModel"]:
            tokenizer_kwargs = {"add_space_before_punct_symbol": True}
        else:
            tokenizer_kwargs = {}
        encoded_prompt = tokenizer.encode(
            preprocessed_prompt_text, add_special_tokens=False, return_tensors="pt", **tokenizer_kwargs
        )
    else:
        prefix = args.prefix if args.prefix else args.padding_text
        encoded_prompt = tokenizer.encode(prefix + prompt_text, add_special_tokens=False, return_tensors="pt")
    encoded_prompt = encoded_prompt.to(device)
    input_ids = None if encoded_prompt.size()[-1] == 0 else encoded_prompt

    if args.jit:
        jit_input_texts = ["enable jit"]
        jit_inputs = base_mod.prepare_jit_inputs(jit_input_texts, model, tokenizer)
        torch._C._jit_set_texpr_fuser_enabled(False)
        model.config.return_dict = False
        import inspect

        if hasattr(model, "forward"):
            sig = inspect.signature(model.forward)
        else:
            sig = inspect.signature(model.__call__)
        jit_inputs = tuple(jit_inputs[key] for key in sig.parameters if jit_inputs.get(key, None) is not None)
        traced_model = torch.jit.trace(model, jit_inputs, strict=False)
        traced_model = torch.jit.freeze(traced_model.eval())
        traced_model(*jit_inputs)
        traced_model(*jit_inputs)
        model = base_mod._ModelFallbackWrapper(traced_model, model)

    for i in range(len(model.transformer.h)):
        model.transformer.h[i].mlp.act = torch.nn.GELU(approximate="tanh")

    ct.init()
    model_enc = ct.nn.from_pytorch(model, model.dummy_inputs["input_ids"].to(device)).encrypt().to(device)
    input_enc = ct.cryptensor(input_ids).to(device)

    before = ct.comm.get().get_communication_stats()
    start = time.perf_counter()
    model_enc(input_enc)
    runtime_seconds = time.perf_counter() - start
    after = ct.comm.get().get_communication_stats()
    payload = {
        "runtime_seconds": float(runtime_seconds),
        "comm_bytes": int(after.get("bytes", 0) - before.get("bytes", 0)),
        "comm_rounds": int(after.get("rounds", 0) - before.get("rounds", 0)),
    }
    _write_operator_only_report(payload)
    return


base_mod.main = _patched_main


if __name__ == "__main__":
    args = base_mod.parse_args()
    if args.comp:
        from crypten.config import cfg

        with cfg.temp_override({"cost.estimate_cost": True, "cost.estimate_mode": "comp"}):
            base_mod.main()
    else:
        from multiprocess_launcher import MultiProcessLauncher

        launcher = MultiProcessLauncher(2, base_mod.main)
        launcher.start()
        launcher.join()
        launcher.terminate()
