#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + '\n')


def prepare_lambada(repo_root: Path, dry_run: bool) -> Path:
    target = repo_root / 'PRECISE' / 'Test' / 'cache' / 'lambada_openai' / 'lambada_test.jsonl'
    if target.exists():
        print(f'[ok] LAMBADA exists: {target}')
        return target
    print(f'[prepare] LAMBADA -> {target}')
    if dry_run:
        return target
    from datasets import load_dataset

    dataset = load_dataset('EleutherAI/lambada_openai', split='test')
    write_jsonl(target, ({'text': str(item['text'])} for item in dataset))
    return target


def prepare_wikitext(repo_root: Path, dry_run: bool) -> Path:
    target = repo_root / 'PRECISE' / 'Test' / 'cache' / 'wikitext103' / 'wiki.test.tokens'
    if target.exists():
        print(f'[ok] WikiText-103 exists: {target}')
        return target
    print(f'[prepare] WikiText-103 -> {target}')
    if dry_run:
        return target
    from datasets import load_dataset

    dataset = load_dataset('wikitext', 'wikitext-103-v1', split='test')
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('w', encoding='utf-8') as handle:
        for item in dataset:
            text = str(item.get('text', ''))
            if text:
                handle.write(text + '\n')
    return target


def prefetch_models(dry_run: bool) -> None:
    model_ids = [
        'gpt2',
        'andeskyl/bert-base-cased-sst2',
        'andeskyl/bert-base-cased-qnli',
        'andeskyl/bert-base-cased-cola',
        'gchhablani/bert-base-cased-finetuned-rte',
        'google/vit-base-patch16-224',
    ]
    print('[prepare] HuggingFace model prefetch')
    for model_id in model_ids:
        print(f'  - {model_id}')
    if dry_run:
        return
    from transformers import AutoModel, AutoModelForImageClassification, AutoModelForSequenceClassification, AutoTokenizer

    for model_id in model_ids:
        if model_id == 'google/vit-base-patch16-224':
            AutoModelForImageClassification.from_pretrained(model_id)
        elif 'bert' in model_id:
            AutoTokenizer.from_pretrained(model_id, use_fast=True)
            AutoModelForSequenceClassification.from_pretrained(model_id)
        else:
            AutoTokenizer.from_pretrained(model_id)
            AutoModel.from_pretrained(model_id)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Prepare public datasets used by the required PRECISE artifact experiments.')
    parser.add_argument('--repo-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--with-models', action='store_true', help='Also prefetch public HuggingFace model checkpoints.')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    prepare_lambada(repo_root, args.dry_run)
    prepare_wikitext(repo_root, args.dry_run)
    if args.with_models:
        prefetch_models(args.dry_run)
    print('[done] required public data preparation complete')


if __name__ == '__main__':
    main()
