#!/usr/bin/env python3
"""textdecodefunctiontext"""
import pathlib

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import torch
import math
from crypten.encoder import FixedPointEncoder

encoder = FixedPointEncoder()
scale = encoder._scale

print("=" * 70)
print("Decode functiontext")
print("=" * 70)
print(f"scale = {scale}")

# text:delta = -1.999985
# text:-131071
test_values = [-131071, -131072, -65536, -65535, 65535, 65536, 131071, 131072]

print(f"\n{'text':>15} | {'text':>15} | {'text':>15} | {'text':>12}")
print("-" * 65)

for encoded in test_values:
    expected = encoded / scale

    tensor = torch.tensor([encoded], dtype=torch.long)
    decoded = encoder.decode(tensor)[0].item()

    err = decoded - expected
    flag = " *** BUG!" if abs(err) > 0.0001 else ""

    print(f"{encoded:>15d} | {expected:>15.6f} | {decoded:>15.6f} | {err:>12.6f}{flag}")

# textdecodefunction
print(f"\n" + "=" * 70)
print("text decode function (tensor = -131071)")
print("=" * 70)

tensor = torch.tensor([-131071], dtype=torch.long)
_scale = scale

# text
correction = (tensor < 0).long()
print(f"correction = {correction[0].item()}")

dividend = tensor.div(_scale - correction, rounding_mode="floor")
print(f"divisor = scale - correction = {_scale} - {correction[0].item()} = {_scale - correction[0].item()}")
print(f"dividend = floor({tensor[0].item()} / {_scale - correction[0].item()}) = {dividend[0].item()}")

remainder = tensor % _scale
print(f"remainder = {tensor[0].item()} % {_scale} = {remainder[0].item()}")

remainder_add = (remainder == 0).long() * _scale * correction
print(f"remainder += ({remainder[0].item()} == 0) * {_scale} * {correction[0].item()} = {remainder_add[0].item()}")
remainder = remainder + remainder_add

result = dividend.float() + remainder.float() / _scale
print(f"result = {dividend[0].item()} + {remainder[0].item()} / {_scale} = {result[0].item()}")

print(f"\ntextresult: {-131071 / scale}")
print(f"textresult: {result[0].item()}")
print(f"text: {result[0].item() - (-131071 / scale)}")

# correcttextdecodetext
print(f"\n" + "=" * 70)
print("correcttext decode text?")
print("=" * 70)

# text
simple = -131071 / scale
print(f"text: {-131071} / {scale} = {simple}")

# textPythontextdivmod
q, r = divmod(-131071, scale)
print(f"Python divmod: quotient={q}, remainder={r}")
print(f"text: {q} + {r}/{scale} = {q + r/scale}")
