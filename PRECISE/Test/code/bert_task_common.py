#!/usr/bin/env python3

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn as nn
from datasets import Dataset, load_dataset
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    default_data_collator,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
SHAFT_ROOT = REPO_ROOT / "SHAFT"
if str(SHAFT_ROOT) not in sys.path:
    sys.path.insert(0, str(SHAFT_ROOT))


TASK_TO_KEYS = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
    "stsb": ("sentence1", "sentence2"),
    "wnli": ("sentence1", "sentence2"),
}

TASK_NUM_LABELS = {
    "cola": 2,
    "mnli": 3,
    "mrpc": 2,
    "qnli": 2,
    "qqp": 2,
    "rte": 2,
    "sst2": 2,
    "stsb": 1,
    "wnli": 2,
}

LOCAL_GLUE_DATA_ROOT = REPO_ROOT / "PRECISE" / "Test" / "cache" / "glue"
LOCAL_GLUE_LABEL_MAPS = {
    "rte": {
        "entailment": 0,
        "not_entailment": 1,
    },
}


class GeluOutputCollector:
    def __init__(self, callback):
        self.callback = callback
        self.handles = []

    def attach(self, model: nn.Module) -> None:
        for _, module in model.named_modules():
            class_name = module.__class__.__name__.lower()
            if "gelu" in class_name:
                self.handles.append(module.register_forward_hook(self._hook))

    def _hook(self, _module: nn.Module, _inputs, output) -> None:
        if isinstance(output, torch.Tensor):
            self.callback(output)

    def clear(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []


def build_sample_ids(indices: Iterable[int]) -> List[str]:
    return [f"sample_{int(index):05d}" for index in indices]


def _load_local_glue_validation_dataset(task_name: str, data_root: Path) -> Dataset | None:
    if task_name == "cola":
        dev_path = data_root / "CoLA" / "dev.tsv"
        if not dev_path.exists():
            return None
        rows = []
        with open(dev_path, "r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle, delimiter="\t")
            for fields in reader:
                if len(fields) < 4:
                    continue
                rows.append(
                    {
                        "sentence": fields[3],
                        "label": int(fields[1]),
                    }
                )
        return Dataset.from_list(rows)

    if task_name == "rte":
        dev_path = data_root / "RTE" / "dev.tsv"
        if not dev_path.exists():
            return None
        label_map = LOCAL_GLUE_LABEL_MAPS["rte"]
        rows = []
        with open(dev_path, "r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle, delimiter="\t")
            for row in reader:
                rows.append(
                    {
                        "sentence1": str(row["sentence1"]),
                        "sentence2": str(row["sentence2"]),
                        "label": int(label_map[str(row["label"])]),
                    }
                )
        return Dataset.from_list(rows)

    return None


def _load_glue_validation_dataset(task_name: str, data_root: Path) -> tuple[Dataset, int]:
    validation_key = "validation_matched" if task_name == "mnli" else "validation"
    try:
        raw_datasets = load_dataset("nyu-mll/glue", task_name)
        raw_validation_dataset = raw_datasets[validation_key]
        num_labels = len(raw_validation_dataset.features["label"].names)
        return raw_validation_dataset, num_labels
    except Exception:
        local_dataset = _load_local_glue_validation_dataset(task_name, data_root)
        if local_dataset is None:
            raise
        return local_dataset, TASK_NUM_LABELS[task_name]


def load_glue_eval_components(
    manifest: Dict[str, object],
    *,
    batch_size: int = 1,
):
    task_name = str(manifest["task_name"])
    model_name_or_path = str(manifest["model_name_or_path"])
    max_length = int(manifest.get("max_length", 128))
    pad_to_max_length = bool(manifest.get("pad_to_max_length", True))
    indices = [int(index) for index in manifest["indices"]]
    local_data_root = Path(str(manifest.get("local_data_root", LOCAL_GLUE_DATA_ROOT)))

    raw_validation_dataset, num_labels = _load_glue_validation_dataset(task_name, local_data_root)
    raw_eval_dataset = raw_validation_dataset.select(indices)

    config = AutoConfig.from_pretrained(
        model_name_or_path,
        num_labels=num_labels,
        finetuning_task=task_name,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    config.pad_token_id = tokenizer.pad_token_id

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        config=config,
    )
    model.eval()

    sentence1_key, sentence2_key = TASK_TO_KEYS[task_name]
    padding = "max_length" if pad_to_max_length else False

    def preprocess_function(examples):
        texts = (
            (examples[sentence1_key],)
            if sentence2_key is None
            else (examples[sentence1_key], examples[sentence2_key])
        )
        encoded = tokenizer(*texts, padding=padding, max_length=max_length, truncation=True)
        encoded["labels"] = examples["label"]
        return encoded

    processed_eval = raw_eval_dataset.map(
        preprocess_function,
        batched=True,
        remove_columns=raw_eval_dataset.column_names,
        desc=f"Tokenizing {task_name} validation subset",
    )

    processed_eval = processed_eval.add_column("sample_id", build_sample_ids(indices))
    processed_eval = processed_eval.add_column("source_index", indices)

    base_collator = default_data_collator if pad_to_max_length else DataCollatorWithPadding(tokenizer)

    def collate_fn(features):
        sample_ids = [feature["sample_id"] for feature in features]
        source_indices = [int(feature["source_index"]) for feature in features]
        stripped_features = [
            {key: value for key, value in feature.items() if key not in {"sample_id", "source_index"}}
            for feature in features
        ]
        batch = base_collator(stripped_features)
        batch["sample_id"] = sample_ids
        batch["source_index"] = torch.tensor(source_indices, dtype=torch.long)
        return batch

    dataloader = DataLoader(
        processed_eval,
        collate_fn=collate_fn,
        batch_size=batch_size,
        shuffle=False,
    )

    return {
        "task_name": task_name,
        "model_name_or_path": model_name_or_path,
        "tokenizer": tokenizer,
        "model": model,
        "eval_dataset": processed_eval,
        "dataloader": dataloader,
        "num_labels": num_labels,
        "max_length": max_length,
    }


def batch_to_device(batch: Dict[str, object], device: torch.device) -> Dict[str, object]:
    moved = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def get_sample_id(batch: Dict[str, object]) -> str:
    sample_id = batch["sample_id"]
    if isinstance(sample_id, (list, tuple)):
        return str(sample_id[0])
    return str(sample_id)


def get_source_index(batch: Dict[str, object]) -> int:
    source_index = batch["source_index"]
    if isinstance(source_index, torch.Tensor):
        return int(source_index.flatten()[0].item())
    if isinstance(source_index, (list, tuple)):
        return int(source_index[0])
    return int(source_index)
