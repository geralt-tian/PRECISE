#!/usr/bin/env python3

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer


REPO_ROOT = Path(__file__).resolve().parents[3]

def _resolve_repo_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else REPO_ROOT / path


def _build_sample_ids(indices: List[int]) -> List[str]:
    return [f"sample_{int(index):05d}" for index in indices]


def _load_jsonl_rows(path: str | Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _split_lambada_text(text: str) -> tuple[str, str]:
    normalized = text.strip()
    if " " not in normalized:
        raise ValueError(f"LAMBADA sample does not contain a separable final word: {text!r}")
    context_text, target_text = normalized.rsplit(" ", 1)
    return context_text, target_text


def load_lambada_entries(
    manifest: Dict[str, object],
    tokenizer: GPT2Tokenizer,
) -> List[Dict[str, object]]:
    data_path = _resolve_repo_path(str(manifest["data_path"]))
    if not data_path.exists():
        raise FileNotFoundError(f"LAMBADA data file not found: {data_path}")

    rows = _load_jsonl_rows(data_path)
    indices = [int(index) for index in manifest["indices"]]
    sample_ids = _build_sample_ids(indices)
    context_len = int(manifest.get("context_len", 128))

    entries: List[Dict[str, object]] = []
    for position, row_index in enumerate(indices):
        row = rows[row_index]
        text = str(row["text"])
        context_text, target_text = _split_lambada_text(text)

        full_ids = tokenizer.encode(text, add_special_tokens=False)
        context_ids = tokenizer.encode(context_text, add_special_tokens=False)
        target_token_ids = full_ids[len(context_ids) :]
        if not target_token_ids:
            raise ValueError(f"Unable to derive target token ids for LAMBADA sample {row_index}")

        truncated_context_ids = context_ids[-context_len:]

        entries.append(
            {
                "sample_id": sample_ids[position],
                "source_index": row_index,
                "text": text,
                "context_text": context_text,
                "target_text": target_text,
                "context_token_ids": truncated_context_ids,
                "target_token_ids": target_token_ids,
            }
        )
    return entries


def load_gpt2_model_and_tokenizer(manifest: Dict[str, object], device: torch.device):
    model_name_or_path = str(manifest["model_name_or_path"])
    tokenizer = GPT2Tokenizer.from_pretrained(model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = GPT2LMHeadModel.from_pretrained(model_name_or_path).to(device)
    model.eval()

    # Align the activation path with the deployed benchmark runner so GELU hooks
    # and approximations operate on a standard module.
    for block in model.transformer.h:
        block.mlp.act = torch.nn.GELU(approximate="tanh")

    return model, tokenizer


def build_teacher_forced_inputs(
    context_token_ids: List[int],
    target_token_ids: List[int],
    *,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    input_ids = list(context_token_ids) + list(target_token_ids[:-1])
    if not input_ids:
        raise ValueError("teacher-forced GPT-2 input cannot be empty")
    input_tensor = torch.tensor([input_ids], dtype=torch.long, device=device)
    return {
        "input_ids": input_tensor,
        "attention_mask": torch.ones_like(input_tensor),
    }


def extract_target_logits(logits: torch.Tensor, target_length: int) -> torch.Tensor:
    if target_length <= 0:
        raise ValueError("target_length must be positive")
    return logits[:, -target_length:, :]


def load_wikitext_blocks(
    manifest: Dict[str, object],
    tokenizer: GPT2Tokenizer,
) -> List[Dict[str, object]]:
    data_path_value = manifest.get("data_path")
    if not data_path_value:
        raise ValueError("WikiText manifest must define a local data_path")
    data_path = _resolve_repo_path(str(data_path_value))
    if not data_path.exists():
        raise FileNotFoundError(f"WikiText data file not found: {data_path}")

    block_size = int(manifest.get("block_size", 128))
    stride = int(manifest.get("stride", block_size))
    max_samples = int(manifest.get("max_samples", 128))

    joined_text = data_path.read_text(encoding="utf-8")
    if not joined_text.strip():
        raise ValueError(f"WikiText data file is empty: {data_path}")

    token_ids = tokenizer.encode(joined_text, add_special_tokens=False)
    if len(token_ids) < block_size:
        raise ValueError(
            f"WikiText token stream too short for block_size={block_size}: only {len(token_ids)} tokens"
        )

    entries: List[Dict[str, object]] = []
    start_positions = range(0, max(len(token_ids) - block_size, 0) + 1, stride)
    for sample_idx, start in enumerate(start_positions):
        if sample_idx >= max_samples:
            break
        block = token_ids[start : start + block_size]
        if len(block) < block_size:
            break
        entries.append(
            {
                "sample_id": f"sample_{sample_idx:05d}",
                "source_index": int(start),
                "input_token_ids": block,
            }
        )

    if not entries:
        raise ValueError("Failed to construct any WikiText evaluation blocks")
    return entries


def compute_causal_lm_nll(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
) -> tuple[float, int]:
    if logits.dim() != 3 or input_ids.dim() != 2:
        raise ValueError("Expected logits shape [B, T, V] and input_ids shape [B, T]")
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    vocab_size = shift_logits.size(-1)
    loss = F.cross_entropy(
        shift_logits.view(-1, vocab_size),
        shift_labels.view(-1),
        reduction="sum",
    )
    token_count = int(shift_labels.numel())
    return float(loss.detach().cpu().item()), token_count
