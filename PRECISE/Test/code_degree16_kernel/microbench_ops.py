#!/usr/bin/env python3
import sys, time
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "SHAFT"))
import torch, crypten
crypten.init()
from crypten.cuda import CUDALongTensor

n = 262144
raw = torch.randint(-2**62, 2**62, (n,), dtype=torch.long, device="cuda")
wrapped = CUDALongTensor(raw.clone())

def t(fn, reps=20):
    fn(); torch.cuda.synchronize()
    s = time.perf_counter()
    for _ in range(reps): fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - s) / reps * 1000

print(f"{'op':28s} {'raw int64 (ms)':>15s} {'CUDALongTensor (ms)':>20s}")
pairs = [
    ("mul tensor*tensor", lambda: raw*raw, lambda: wrapped*wrapped),
    ("mul scalar*tensor", lambda: -7297249*raw, lambda: -7297249*wrapped),
    ("add tensor+tensor", lambda: raw+raw, lambda: wrapped+wrapped),
    ("rshift >> 17", lambda: raw >> 17, lambda: wrapped >> 17),
    ("neg", lambda: -raw, lambda: -wrapped),
]
for name, f_raw, f_wrap in pairs:
    print(f"{name:28s} {t(f_raw):15.3f} {t(f_wrap):20.3f}")
