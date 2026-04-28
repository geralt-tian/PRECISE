#!/usr/bin/env python3

"""
Download Hugging Face model repositories to a local directory using
range-based parallel downloads.

This is intended for environments where `from_pretrained()` works but
downloads are extremely slow or stall on large files.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import requests
from huggingface_hub import HfApi


DEFAULT_BASE_URL = "https://hf-mirror.com"
SMALL_FILE_THRESHOLD = 8 * 1024 * 1024


@dataclass
class RepoFile:
    name: str
    size: Optional[int]


def build_session(timeout: int) -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": "codex-parallel-downloader/1.0"})
    session.request_timeout = timeout
    return session


def list_repo_files(repo_id: str) -> list[RepoFile]:
    api = HfApi()
    info = api.model_info(repo_id, files_metadata=True)
    files = []
    for sibling in info.siblings:
        name = sibling.rfilename
        if name.startswith("."):
            continue
        if name.endswith("/") or "/onnx/" in f"/{name}":
            continue
        files.append(RepoFile(name=name, size=getattr(sibling, "size", None)))
    return files


def resolve_url(base_url: str, repo_id: str, filename: str) -> str:
    return f"{base_url.rstrip('/')}/{repo_id}/resolve/main/{filename}"


def download_small_file(session: requests.Session, url: str, destination: Path, timeout: int, retries: int) -> None:
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            with session.get(url, stream=True, timeout=timeout) as response:
                response.raise_for_status()
                tmp_path = destination.with_suffix(destination.suffix + ".part")
                with tmp_path.open("wb") as handle:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
                tmp_path.replace(destination)
                return
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            print(f"  retry {attempt}/{retries} for {destination.name}: {exc}", flush=True)
            time.sleep(min(5 * attempt, 20))
    raise RuntimeError(f"failed to download {destination.name}") from last_error


def fetch_range(url: str, start: int, end: int, timeout: int, retries: int) -> tuple[int, bytes]:
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=timeout)
            response.raise_for_status()
            return start, response.content
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(min(5 * attempt, 20))
    raise RuntimeError(f"failed range {start}-{end}") from last_error


def download_large_file(
    url: str,
    destination: Path,
    size: int,
    chunk_size: int,
    workers: int,
    timeout: int,
    retries: int,
) -> None:
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    if tmp_path.exists() and tmp_path.stat().st_size != size:
        tmp_path.unlink()
    if not tmp_path.exists():
        with tmp_path.open("wb") as handle:
            handle.truncate(size)

    total_chunks = math.ceil(size / chunk_size)
    completed = 0
    downloaded_bytes = 0
    started = time.time()

    with tmp_path.open("r+b") as handle:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            future_to_span = {}
            for chunk_index in range(total_chunks):
                start = chunk_index * chunk_size
                end = min(size - 1, start + chunk_size - 1)
                future = executor.submit(fetch_range, url, start, end, timeout, retries)
                future_to_span[future] = (start, end)

            for future in concurrent.futures.as_completed(future_to_span):
                start, data = future.result()
                handle.seek(start)
                handle.write(data)
                completed += 1
                downloaded_bytes += len(data)
                if completed == total_chunks or completed % max(1, total_chunks // 20) == 0:
                    elapsed = max(time.time() - started, 1e-6)
                    speed = downloaded_bytes / 1024 / 1024 / elapsed
                    print(
                        f"  chunks {completed}/{total_chunks} "
                        f"downloaded={downloaded_bytes / 1024 / 1024:.1f}MB "
                        f"speed={speed:.3f}MB/s",
                        flush=True,
                    )

    tmp_path.replace(destination)


def should_skip(destination: Path, size: Optional[int]) -> bool:
    if not destination.exists():
        return False
    if size is None:
        return True
    return destination.stat().st_size == size


def filter_files(files: Iterable[RepoFile], include: Optional[set[str]]) -> list[RepoFile]:
    if include is None:
        return list(files)
    return [file for file in files if file.name in include]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True, help="Hugging Face repo id, e.g. andeskyl/bert-base-cased-qnli")
    parser.add_argument("--output-dir", type=Path, required=True, help="Local directory to store the model files.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Base model host. Defaults to hf-mirror.com.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel workers for large files.")
    parser.add_argument("--chunk-size-mb", type=int, default=4, help="Chunk size in MB for range downloads.")
    parser.add_argument("--timeout", type=int, default=120, help="Per-request timeout in seconds.")
    parser.add_argument("--retries", type=int, default=5, help="Retries per request.")
    parser.add_argument(
        "--include",
        type=str,
        default=None,
        help="Comma-separated whitelist of filenames to download. Defaults to all top-level files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    include = None
    if args.include:
        include = {name.strip() for name in args.include.split(",") if name.strip()}

    files = filter_files(list_repo_files(args.repo_id), include)
    if not files:
        raise ValueError("no files selected for download")

    session = build_session(args.timeout)
    chunk_size = args.chunk_size_mb * 1024 * 1024

    print(f"repo: {args.repo_id}", flush=True)
    print(f"output: {args.output_dir}", flush=True)
    print(f"base_url: {args.base_url}", flush=True)
    print(f"workers: {args.workers}, chunk_size_mb: {args.chunk_size_mb}", flush=True)

    for repo_file in files:
        destination = args.output_dir / repo_file.name
        if should_skip(destination, repo_file.size):
            print(f"skip {repo_file.name} (already present)", flush=True)
            continue

        url = resolve_url(args.base_url, args.repo_id, repo_file.name)
        print(f"download {repo_file.name} size={repo_file.size}", flush=True)

        if repo_file.size is None or repo_file.size <= SMALL_FILE_THRESHOLD:
            download_small_file(session, url, destination, timeout=args.timeout, retries=args.retries)
        else:
            download_large_file(
                url=url,
                destination=destination,
                size=repo_file.size,
                chunk_size=chunk_size,
                workers=args.workers,
                timeout=args.timeout,
                retries=args.retries,
            )
        print(f"done {repo_file.name}", flush=True)


if __name__ == "__main__":
    main()
