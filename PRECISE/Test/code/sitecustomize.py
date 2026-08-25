#!/usr/bin/env python3
"""Delegate to the full sitecustomize in code_multitask_e2e (installs SHAFT fork
path + degree16/sigmoid17/tanh17 patches + all runtime hooks). The old minimal
version here shadowed it whenever Test/code was first on PYTHONPATH."""

from pathlib import Path

_full_dir = Path(__file__).resolve().parent.parent / "code_multitask_e2e"
_full_path = _full_dir / "sitecustomize.py"
_source = _full_path.read_text()
exec(compile(_source, str(_full_path), "exec"), {"__file__": str(_full_path), "__name__": "sitecustomize"})
