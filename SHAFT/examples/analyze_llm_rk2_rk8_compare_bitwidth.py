#!/usr/bin/env python3

"""
Analyze RK2 / RK8 comparison-input bitwidths for SHAFT LLM example tasks.

This script evaluates the unique LLM task/input settings used by SHAFT's
`examples/text-classification` and `examples/text-generation` scripts and
records the plaintext comparison inputs that would be consumed by the user's
custom algorithms:

  - RK8 GELU: x - tau, x + tau
  - RK2 Softmax clip: logits - upper, lower - logits

The analysis is plaintext-only, but the compare inputs and fixed-point
encodings match the comparison operands that matter for bitwidth decisions.
"""

from __future__ import annotations

import argparse
import json
import math
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, GPT2LMHeadModel, GPT2Tokenizer


REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "SHAFT" / "configs" / "default.yaml"
OUTPUT_DIR = REPO_ROOT / "SHAFT" / "result" / "llm_rk2_rk8_compare_bitwidth"
LOCAL_MODEL_ROOT = REPO_ROOT / "SHAFT" / "model_cache"
INT32_LIMIT = 2**31

COMPARE_LABELS = {
    "gelu_x_minus_tau": "RK8 GELU: x - tau",
    "gelu_x_plus_tau": "RK8 GELU: x + tau",
    "softmax_logits_minus_upper": "RK2 Softmax: logits - upper",
    "softmax_lower_minus_logits": "RK2 Softmax: lower - logits",
}

TEXT_TASK_TO_KEYS = {
    "qnli": ("question", "sentence"),
    "sst2": ("sentence", None),
}

TASK_SPECS = [
    {
        "name": "bert-base-qnli-len128",
        "category": "text-classification",
        "model_name": "andeskyl/bert-base-cased-qnli",
        "local_dir_name": "bert-base-cased-qnli",
        "task_name": "qnli",
        "max_length": 128,
        "len_filter": 128,
        "stop_after_first_match": True,
        "model_kind": "bert",
    },
    {
        "name": "bert-large-qnli-len128",
        "category": "text-classification",
        "model_name": "andeskyl/bert-large-cased-qnli",
        "local_dir_name": "bert-large-cased-qnli",
        "task_name": "qnli",
        "max_length": 128,
        "len_filter": 128,
        "stop_after_first_match": True,
        "model_kind": "bert",
    },
    {
        "name": "bert-base-sst2-max128",
        "category": "text-classification",
        "model_name": "andeskyl/bert-base-cased-sst2",
        "local_dir_name": "bert-base-cased-sst2",
        "task_name": "sst2",
        "max_length": 128,
        "len_filter": None,
        "model_kind": "bert",
    },
    {
        "name": "gpt2-len64",
        "category": "text-generation",
        "model_name": "openai-community/gpt2",
        "local_dir_name": "gpt2",
        "prompt_length": 64,
        "model_kind": "gpt2",
    },
    {
        "name": "gpt2-len128",
        "category": "text-generation",
        "model_name": "openai-community/gpt2",
        "local_dir_name": "gpt2",
        "prompt_length": 128,
        "model_kind": "gpt2",
    },
]

COMPARE_SITE_MANIFEST = [
    {
        "site": "gelu_x_minus_tau",
        "label": COMPARE_LABELS["gelu_x_minus_tau"],
        "origin": "SHAFT/crypten/common/functions/approximations.py:658",
        "detail": "RK8 GELU compares x against +tau through millionaire_gt_public(x, tau).",
    },
    {
        "site": "gelu_x_plus_tau",
        "label": COMPARE_LABELS["gelu_x_plus_tau"],
        "origin": "SHAFT/crypten/common/functions/approximations.py:658",
        "detail": "RK8 GELU compares x against -tau through millionaire_gt_public(x, -tau).",
    },
    {
        "site": "softmax_logits_minus_upper",
        "label": COMPARE_LABELS["softmax_logits_minus_upper"],
        "origin": "SHAFT/crypten/common/functions/approximations.py:797",
        "detail": "RK2 softmax clip uses ReLU(logits - upper).",
    },
    {
        "site": "softmax_lower_minus_logits",
        "label": COMPARE_LABELS["softmax_lower_minus_logits"],
        "origin": "SHAFT/crypten/common/functions/approximations.py:797",
        "detail": "RK2 softmax clip uses ReLU(lower - logits).",
    },
]


def encode_fixed_point(tensor: torch.Tensor, precision_bits: int) -> torch.Tensor:
    return (tensor * (2**precision_bits)).long()


def trunc_encode_float64(tensor: torch.Tensor, precision_bits: int) -> torch.Tensor:
    scale = float(2**precision_bits)
    return torch.trunc(tensor.to(torch.float64) * scale)


def module_sort_key(item: Dict[str, object]) -> Tuple[int, str]:
    return (-int(item["encoded_absmax"]), str(item["module_name"]))


@dataclass
class WorstLocation:
    task_name: Optional[str] = None
    sample_label: Optional[str] = None
    module_name: Optional[str] = None
    float_value: Optional[float] = None
    encoded_value: Optional[int] = None

    def to_dict(self) -> Optional[Dict[str, object]]:
        if self.task_name is None:
            return None
        return {
            "task_name": self.task_name,
            "sample_label": self.sample_label,
            "module_name": self.module_name,
            "float_value": self.float_value,
            "encoded_value": self.encoded_value,
        }


class RangeAccumulator:
    def __init__(self, module_name: str, precision_bits: int):
        self.module_name = module_name
        self.precision_bits = precision_bits
        self.count = 0
        self.tensor_count = 0
        self.float_min = math.inf
        self.float_max = -math.inf
        self.float_absmax = 0.0
        self.encoded_min = math.inf
        self.encoded_max = -math.inf
        self.encoded_absmax = 0
        self.int32_safe = True
        self.overflow_count = 0
        self.nan_count = 0
        self.inf_count = 0
        self.worst_location = WorstLocation()

    def update(
        self,
        tensor: torch.Tensor,
        task_name: str,
        sample_label: str,
        module_name_override: Optional[str] = None,
    ) -> None:
        flat = tensor.detach().reshape(-1)
        if flat.numel() == 0:
            return

        finite_mask = torch.isfinite(flat)
        non_finite = flat[~finite_mask]
        if non_finite.numel():
            self.nan_count += int(torch.isnan(non_finite).sum().item())
            self.inf_count += int(torch.isinf(non_finite).sum().item())

        finite = flat[finite_mask]
        if finite.numel() == 0:
            self.tensor_count += 1
            return

        encoded = trunc_encode_float64(finite, self.precision_bits)
        encoded_abs = encoded.abs()

        self.tensor_count += 1
        self.count += int(finite.numel())

        current_float_min = float(finite.min().item())
        current_float_max = float(finite.max().item())
        current_float_absmax = float(finite.abs().max().item())
        current_encoded_min = int(encoded.min().item())
        current_encoded_max = int(encoded.max().item())
        current_encoded_absmax = int(encoded_abs.max().item())

        previous_encoded_absmax = self.encoded_absmax

        self.float_min = min(self.float_min, current_float_min)
        self.float_max = max(self.float_max, current_float_max)
        self.float_absmax = max(self.float_absmax, current_float_absmax)
        self.encoded_min = min(self.encoded_min, current_encoded_min)
        self.encoded_max = max(self.encoded_max, current_encoded_max)
        self.encoded_absmax = max(self.encoded_absmax, current_encoded_absmax)

        overflow_mask = encoded_abs >= INT32_LIMIT
        overflow_count = int(overflow_mask.sum().item())
        self.overflow_count += overflow_count
        if overflow_count:
            self.int32_safe = False

        if current_encoded_absmax >= previous_encoded_absmax:
            worst_index = int(encoded_abs.argmax().item())
            self.worst_location = WorstLocation(
                task_name=task_name,
                sample_label=sample_label,
                module_name=module_name_override or self.module_name,
                float_value=float(finite[worst_index].item()),
                encoded_value=int(encoded[worst_index].item()),
            )

    def to_dict(self) -> Dict[str, object]:
        if self.count == 0:
            float_min = None
            float_max = None
            encoded_min = None
            encoded_max = None
        else:
            float_min = self.float_min
            float_max = self.float_max
            encoded_min = int(self.encoded_min)
            encoded_max = int(self.encoded_max)

        return {
            "module_name": self.module_name,
            "precision_bits": self.precision_bits,
            "count": self.count,
            "tensor_count": self.tensor_count,
            "float_min": float_min,
            "float_max": float_max,
            "float_absmax": self.float_absmax,
            "encoded_min": encoded_min,
            "encoded_max": encoded_max,
            "encoded_absmax": int(self.encoded_absmax),
            "int32_safe": self.int32_safe,
            "overflow_count": self.overflow_count,
            "nan_count": self.nan_count,
            "inf_count": self.inf_count,
            "worst_location": self.worst_location.to_dict(),
        }


class TaskCollector:
    def __init__(self, task_name: str, precision_bits: int):
        self.task_name = task_name
        self.precision_bits = precision_bits
        self.current_sample_label: Optional[str] = None
        self.handles: List[torch.utils.hooks.RemovableHandle] = []
        self.attention_stack: List[str] = []
        self.global_stats = {
            site: RangeAccumulator(module_name=f"{site}::global", precision_bits=precision_bits)
            for site in COMPARE_LABELS
        }
        self.module_stats = {site: {} for site in COMPARE_LABELS}

    def set_current_sample(self, sample_label: str) -> None:
        self.current_sample_label = sample_label

    def _get_module_acc(self, site: str, module_name: str) -> RangeAccumulator:
        if module_name not in self.module_stats[site]:
            self.module_stats[site][module_name] = RangeAccumulator(
                module_name=module_name,
                precision_bits=self.precision_bits,
            )
        return self.module_stats[site][module_name]

    def record(self, site: str, module_name: str, tensor: torch.Tensor) -> None:
        if self.current_sample_label is None:
            raise RuntimeError("current sample label is not set")
        self.global_stats[site].update(
            tensor,
            task_name=self.task_name,
            sample_label=self.current_sample_label,
            module_name_override=module_name,
        )
        self._get_module_acc(site, module_name).update(
            tensor,
            task_name=self.task_name,
            sample_label=self.current_sample_label,
        )

    def push_attention(self, module_name: str) -> None:
        self.attention_stack.append(module_name)

    def pop_attention(self) -> None:
        if self.attention_stack:
            self.attention_stack.pop()

    def current_attention(self) -> Optional[str]:
        if not self.attention_stack:
            return None
        return self.attention_stack[-1]

    def build_report(self, top_k: int) -> Dict[str, object]:
        module_summary = {}
        top_modules = {}
        for site, stats_by_module in self.module_stats.items():
            items = sorted((acc.to_dict() for acc in stats_by_module.values()), key=module_sort_key)
            module_summary[site] = items
            top_modules[site] = items[:top_k]

        return {
            "global_summary": {site: acc.to_dict() for site, acc in self.global_stats.items()},
            "module_summary": module_summary,
            "top_modules": top_modules,
        }

    def remove_hooks(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []


class RK2RK8Analyzer:
    def __init__(self, precision_bits: int, tau: float, upper: float, lower: float):
        self.precision_bits = precision_bits
        self.tau = tau
        self.upper = upper
        self.lower = lower

    def is_gelu_module(self, module: nn.Module) -> bool:
        name = module.__class__.__name__
        return isinstance(module, nn.GELU) or "GELU" in name

    def is_attention_module(self, model_kind: str, module: nn.Module) -> bool:
        class_name = module.__class__.__name__
        if model_kind == "bert":
            return class_name == "BertSelfAttention"
        if model_kind == "gpt2":
            return class_name == "GPT2Attention"
        return False

    def register_hooks(self, model: nn.Module, task_spec: Dict[str, object], collector: TaskCollector) -> None:
        for name, module in model.named_modules():
            if self.is_gelu_module(module):
                collector.handles.append(module.register_forward_pre_hook(self._gelu_prehook(name, collector)))
            if self.is_attention_module(str(task_spec["model_kind"]), module):
                collector.handles.append(module.register_forward_pre_hook(self._attention_enter(name, collector)))
                collector.handles.append(module.register_forward_hook(self._attention_exit(collector)))

    def _gelu_prehook(self, module_name: str, collector: TaskCollector):
        def hook_fn(_module: nn.Module, inputs: Tuple[torch.Tensor, ...]) -> None:
            if not inputs:
                return
            x = inputs[0]
            collector.record("gelu_x_minus_tau", module_name, x - self.tau)
            collector.record("gelu_x_plus_tau", module_name, x + self.tau)

        return hook_fn

    def _attention_enter(self, module_name: str, collector: TaskCollector):
        def hook_fn(_module: nn.Module, _inputs: Tuple[torch.Tensor, ...]) -> None:
            collector.push_attention(module_name)

        return hook_fn

    def _attention_exit(self, collector: TaskCollector):
        def hook_fn(_module: nn.Module, _inputs: Tuple[torch.Tensor, ...], _output: object) -> None:
            collector.pop_attention()

        return hook_fn

    @contextmanager
    def patched_softmax(self, collector: TaskCollector):
        original_softmax = F.softmax

        def wrapped_softmax(input_tensor: torch.Tensor, *args, **kwargs):
            result = original_softmax(input_tensor, *args, **kwargs)
            module_name = collector.current_attention()
            if module_name is not None:
                collector.record("softmax_logits_minus_upper", module_name, input_tensor - self.upper)
                collector.record("softmax_lower_minus_logits", module_name, self.lower - input_tensor)
            return result

        F.softmax = wrapped_softmax
        try:
            yield
        finally:
            F.softmax = original_softmax


def load_config(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_classification_samples(task_spec: Dict[str, object], tokenizer, max_samples: Optional[int]) -> List[Dict[str, object]]:
    raw_dataset = load_dataset("nyu-mll/glue", str(task_spec["task_name"]), split="validation")
    sentence1_key, sentence2_key = TEXT_TASK_TO_KEYS[str(task_spec["task_name"])]
    samples = []
    for idx, example in enumerate(raw_dataset):
        texts = (example[sentence1_key],) if sentence2_key is None else (example[sentence1_key], example[sentence2_key])
        encoded = tokenizer(*texts, truncation=True, max_length=int(task_spec["max_length"]), return_tensors="pt")
        seq_len = int(encoded["input_ids"].shape[1])
        len_filter = task_spec.get("len_filter")
        if len_filter is not None and seq_len != int(len_filter):
            continue
        sample = {
            "sample_label": f"{task_spec['task_name']}#{idx}:len={seq_len}",
            "model_inputs": {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
            },
        }
        if "token_type_ids" in encoded:
            sample["model_inputs"]["token_type_ids"] = encoded["token_type_ids"]
        samples.append(sample)
        if bool(task_spec.get("stop_after_first_match")):
            break
        if max_samples is not None and len(samples) >= max_samples:
            break
    return samples


def build_gpt2_samples(task_spec: Dict[str, object], tokenizer) -> List[Dict[str, object]]:
    prompt_text = "test" * int(task_spec["prompt_length"])
    encoded = tokenizer.encode(prompt_text, add_special_tokens=False, return_tensors="pt")
    return [
        {
            "sample_label": f"prompt_len={task_spec['prompt_length']}:tokens={int(encoded.shape[1])}",
            "model_inputs": {
                "input_ids": encoded,
            },
        }
    ]


def move_inputs_to_device(model_inputs: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in model_inputs.items()}


def replace_gpt2_activations(model: GPT2LMHeadModel) -> None:
    for block in model.transformer.h:
        block.mlp.act = nn.GELU(approximate="tanh")


def render_table(rows: Iterable[List[object]]) -> List[str]:
    return ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]


def format_range(item: Dict[str, object], prefix: str) -> str:
    lower = item[f"{prefix}_min"]
    upper = item[f"{prefix}_max"]
    absmax = item[f"{prefix}_absmax"]
    if lower is None or upper is None:
        return "n/a"
    return f"[{lower}, {upper}] (absmax={absmax})"


def build_markdown_report(report: Dict[str, object]) -> str:
    lines: List[str] = []
    lines.append("# SHAFT LLM RK2/RK8 Compare Bitwidth Report")
    lines.append("")
    lines.append("## Scope")
    lines.append("")
    lines.append("- Compare sites follow the user's custom algorithms, not SHAFT's default example config.")
    lines.append(f"- RK8 GELU tau: `{report['compare_config']['gelu_rk8_tau']}`")
    lines.append(f"- RK2 Softmax clip upper/lower: `{report['compare_config']['softmax_rk2_upper']}`, `{report['compare_config']['softmax_rk2_lower']}`")
    lines.append(f"- Fixed-point precision bits: `{report['precision_bits']}`")
    lines.append("")

    lines.append("## Compare Site Manifest")
    lines.append("")
    for item in report["compare_site_manifest"]:
        lines.append(f"- `{item['label']}` from `{item['origin']}`")
        lines.append(f"  {item['detail']}")
    lines.append("")

    lines.append("## Task Summary")
    lines.append("")
    header = [
        "Task",
        "Samples",
        "Worst site",
        "Worst encoded absmax",
        "Overall int32 safe",
        "Worst module",
        "Worst sample",
    ]
    rows = [header, ["---"] * len(header)]

    for task_name, task_report in report["tasks"].items():
        task_sites = task_report["global_summary"]
        worst_site = max(task_sites, key=lambda site: task_sites[site]["encoded_absmax"])
        worst_item = task_sites[worst_site]
        worst_location = worst_item["worst_location"] or {}
        overall_safe = all(task_sites[site]["int32_safe"] for site in COMPARE_LABELS)
        rows.append(
            [
                task_name,
                task_report["num_samples"],
                COMPARE_LABELS[worst_site],
                worst_item["encoded_absmax"],
                overall_safe,
                worst_location.get("module_name", "n/a"),
                worst_location.get("sample_label", "n/a"),
            ]
        )
    lines.extend(render_table(rows))
    lines.append("")

    lines.append("## Per Task Details")
    lines.append("")
    for task_name, task_report in report["tasks"].items():
        lines.append(f"### {task_name}")
        lines.append("")
        header = [
            "Compare site",
            "Count",
            "Float range",
            "Encoded range",
            "Int32 safe",
            "Overflow count",
        ]
        rows = [header, ["---"] * len(header)]
        for site in COMPARE_LABELS:
            item = task_report["global_summary"][site]
            rows.append(
                [
                    COMPARE_LABELS[site],
                    item["count"],
                    format_range(item, "float"),
                    format_range(item, "encoded"),
                    item["int32_safe"],
                    item["overflow_count"],
                ]
            )
        lines.extend(render_table(rows))
        lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config-path",
        type=Path,
        default=CONFIG_PATH,
        help="Path to SHAFT default config.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Output directory for JSON and Markdown reports.",
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        default=LOCAL_MODEL_ROOT,
        help="Optional local model root. If <model-root>/<local_dir_name> exists, load from there first.",
    )
    parser.add_argument(
        "--precision-bits",
        type=int,
        default=None,
        help="Override fixed-point precision bits. Defaults to SHAFT config.",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=None,
        help="Override RK8 GELU tau. Defaults to SHAFT config.",
    )
    parser.add_argument(
        "--upper",
        type=float,
        default=None,
        help="Override RK2 Softmax clip upper bound. Defaults to SHAFT config.",
    )
    parser.add_argument(
        "--lower",
        type=float,
        default=None,
        help="Override RK2 Softmax clip lower bound. Defaults to SHAFT config.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Execution device.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of top modules to store per compare site.",
    )
    parser.add_argument(
        "--tasks",
        type=str,
        default=None,
        help="Comma-separated subset of task names to run. Defaults to all tasks.",
    )
    parser.add_argument(
        "--max-classification-samples",
        type=int,
        default=None,
        help="Optional cap for text-classification samples per task, useful for smoke tests.",
    )
    return parser.parse_args()


def has_complete_local_model(task_spec: Dict[str, object], local_dir: Path) -> bool:
    required_files = ["config.json"]
    model_kind = str(task_spec["model_kind"])
    if model_kind == "gpt2":
        required_files.extend(["model.safetensors", "vocab.json", "merges.txt"])
    else:
        required_files.extend(["model.safetensors", "vocab.txt"])
    return all((local_dir / filename).is_file() for filename in required_files)


def resolve_model_source(task_spec: Dict[str, object], model_root: Path) -> Tuple[str, str]:
    local_dir = model_root / str(task_spec["local_dir_name"])
    if local_dir.is_dir() and has_complete_local_model(task_spec, local_dir):
        return str(local_dir), f"local:{local_dir}"
    return str(task_spec["model_name"]), f"hub:{task_spec['model_name']}"


def main() -> None:
    args = parse_args()
    config = load_config(args.config_path)
    precision_bits = int(args.precision_bits if args.precision_bits is not None else config["encoder"]["precision_bits"])
    tau = float(args.tau if args.tau is not None else config["functions"]["gelu_rk8_tau"])
    upper = float(args.upper if args.upper is not None else config["functions"]["softmax_ode_ub"])
    lower = float(args.lower if args.lower is not None else config["functions"]["softmax_ode_lb"])

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    analyzer = RK2RK8Analyzer(precision_bits=precision_bits, tau=tau, upper=upper, lower=lower)
    task_reports = {}
    selected_tasks = None
    if args.tasks:
        selected_tasks = {task.strip() for task in args.tasks.split(",") if task.strip()}

    started_at = datetime.utcnow().isoformat(timespec="seconds") + "Z"

    with torch.no_grad():
        for task_spec in TASK_SPECS:
            task_name = str(task_spec["name"])
            if selected_tasks is not None and task_name not in selected_tasks:
                continue
            model_name, model_source = resolve_model_source(task_spec, args.model_root)
            model_kind = str(task_spec["model_kind"])
            print(f"Loading task {task_name} ({model_source})")

            if model_kind == "gpt2":
                tokenizer = GPT2Tokenizer.from_pretrained(model_name)
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                model = GPT2LMHeadModel.from_pretrained(model_name).to(device).eval()
                replace_gpt2_activations(model)
                samples = build_gpt2_samples(task_spec, tokenizer)
            else:
                tokenizer = AutoTokenizer.from_pretrained(model_name)
                model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
                samples = build_classification_samples(task_spec, tokenizer, args.max_classification_samples)

            collector = TaskCollector(task_name=task_name, precision_bits=precision_bits)
            analyzer.register_hooks(model, task_spec, collector)

            with analyzer.patched_softmax(collector):
                for sample_index, sample in enumerate(samples, start=1):
                    collector.set_current_sample(str(sample["sample_label"]))
                    model_inputs = move_inputs_to_device(sample["model_inputs"], device)
                    model(**model_inputs)
                    if sample_index % 100 == 0 or sample_index == len(samples):
                        print(f"  [{sample_index}/{len(samples)}] {task_name}")

            task_report = collector.build_report(top_k=args.top_k)
            task_report["model_name"] = str(task_spec["model_name"])
            task_report["model_source"] = model_source
            task_report["num_samples"] = len(samples)
            task_report["category"] = str(task_spec["category"])
            task_reports[task_name] = task_report

            collector.remove_hooks()
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    finished_at = datetime.utcnow().isoformat(timespec="seconds") + "Z"

    overall = {}
    for site in COMPARE_LABELS:
        worst_task = max(task_reports, key=lambda task: task_reports[task]["global_summary"][site]["encoded_absmax"])
        overall[site] = {
            "worst_task": worst_task,
            "summary": task_reports[worst_task]["global_summary"][site],
        }

    report = {
        "precision_bits": precision_bits,
        "compare_config": {
            "gelu_rk8_tau": tau,
            "softmax_rk2_upper": upper,
            "softmax_rk2_lower": lower,
        },
        "int32_signed_limit": {
            "min": -INT32_LIMIT,
            "max": INT32_LIMIT - 1,
        },
        "runtime": {
            "device": str(device),
            "started_at": started_at,
            "finished_at": finished_at,
        },
        "local_model_root": str(args.model_root),
        "compare_site_manifest": COMPARE_SITE_MANIFEST,
        "tasks": task_reports,
        "overall": overall,
    }

    json_path = args.output_dir / "llm_rk2_rk8_compare_bitwidth_report.json"
    markdown_path = args.output_dir / "llm_rk2_rk8_compare_bitwidth_report.md"

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    markdown_path.write_text(build_markdown_report(report), encoding="utf-8")

    print(f"JSON report written to {json_path}")
    print(f"Markdown summary written to {markdown_path}")


if __name__ == "__main__":
    main()
