#!/usr/bin/env python3
"""analysisdecodefunctiontext"""

import torch

scale = 65536

print("=" * 80)
print("analysis decode functiontext")
print("=" * 80)

test_cases = [
    -131072,  # -2 * scale (text0text)
    -131071,  # -2 * scale + 1
    -65536,   # -1 * scale (text0text)
    -65535,   # -1 * scale + 1
    -1,       # text0text
    0,
    1,
    65535,    # scale - 1
    65536,    # scale
    131071,   # 2 * scale - 1
    131072,   # 2 * scale
]

print(f"\n{'text':>12} | {'text':>12} | {'textdecode':>12} | {'text':>12} | {'text':>10}")
print("-" * 75)

for tensor_val in test_cases:
    tensor = torch.tensor([tensor_val], dtype=torch.long)
    expected = tensor_val / scale

    # textdecodetext
    correction = (tensor < 0).long()
    dividend = tensor.div(scale - correction, rounding_mode="floor")
    remainder = tensor % scale
    remainder += (remainder == 0).long() * scale * correction
    original_result = (dividend.float() + remainder.float() / scale)[0].item()

    # text
    simple_result = tensor_val / scale

    err = original_result - expected
    flag = " *** BUG!" if abs(err) > 0.0001 else ""

    print(f"{tensor_val:>12} | {expected:>12.6f} | {original_result:>12.6f} | {simple_result:>12.6f} | {err:>10.6f}{flag}")

print("\n" + "=" * 80)
print("analysis:scale - correction text")
print("=" * 80)

# textanalysistext0text
print("\n[text0text]")
for tensor_val in [-131072, -65536]:
    tensor = torch.tensor([tensor_val], dtype=torch.long)

    print(f"\ntensor = {tensor_val}")
    print(f"  Python floor division: {tensor_val} // {scale} = {tensor_val // scale}")
    print(f"  Python modulo: {tensor_val} % {scale} = {tensor_val % scale}")

    # text scale text
    div_by_scale = tensor.div(scale, rounding_mode="floor")[0].item()
    mod_by_scale = tensor_val % scale
    result_simple = div_by_scale + mod_by_scale / scale
    print(f"  textscaletext: floor({tensor_val}/{scale})={div_by_scale}, text={mod_by_scale}, result={result_simple}")

    # text scale-1 text
    div_by_scale_minus_1 = tensor.div(scale - 1, rounding_mode="floor")[0].item()
    mod_by_scale = tensor_val % scale
    mod_adjusted = mod_by_scale + (scale if mod_by_scale == 0 else 0)
    result_adjusted = div_by_scale_minus_1 + mod_adjusted / scale
    print(f"  textscale-1text: floor({tensor_val}/{scale-1})={div_by_scale_minus_1}, text={mod_adjusted}, result={result_adjusted}")
