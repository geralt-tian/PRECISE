#!/usr/bin/env python3
"""
texttest CrypTen Cross text Stack moduletext
text ONNX text,texttestmoduletext
"""
import pathlib

import torch
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import crypten as ct
from crypten.nn import Cross, Stack

# text CrypTen
ct.init()

print("="*70)
print("test Cross text Stack module(plaintexttext)")
print("="*70)

# ============================================================================
# test 1: Cross moduletext
# ============================================================================
print("\n[test 1] Cross module - text")
print("-"*70)

b1 = torch.tensor([[1.0, 0.0, 0.0]])  # xtext
b2 = torch.tensor([[0.0, 1.0, 0.0]])  # ytext

# PyTorch text
torch_result = torch.cross(b1, b2, dim=-1)

# CrypTen Cross module
cross_module = Cross(dim=-1)
crypten_result = cross_module([b1, b2])

print(f"b1 (xtext): {b1}")
print(f"b2 (ytext): {b2}")
print(f"PyTorch cross:  {torch_result}")
print(f"CrypTen Cross:  {crypten_result}")

if torch.allclose(torch_result, crypten_result, atol=1e-6):
    print("✅ Cross texttestpassed!")
else:
    print("❌ Cross texttestfailed!")
    print(f"   text: {(torch_result - crypten_result).abs().max():.6f}")

# ============================================================================
# test 2: Cross text
# ============================================================================
print("\n[test 2] Cross module - textcompute")
print("-"*70)

# text rotation_6d_to_matrix text
rotation_6d = torch.tensor([[0.9, 0.1, 0.0, -0.1, 0.9, 0.2]])

a1 = rotation_6d[..., :3]
a2 = rotation_6d[..., 3:]

# text-text
b1 = torch.nn.functional.normalize(a1, dim=-1)
proj = (b1 * a2).sum(-1, keepdim=True)
b2 = a2 - proj * b1
b2 = torch.nn.functional.normalize(b2, dim=-1)

# PyTorch
torch_b3 = torch.cross(b1, b2, dim=-1)

# CrypTen
crypten_b3 = cross_module([b1, b2])

print(f"b1 (text): {b1}")
print(f"b2 (text): {b2}")
print(f"PyTorch b3:  {torch_b3}")
print(f"CrypTen b3:  {crypten_b3}")

if torch.allclose(torch_b3, crypten_b3, atol=1e-6):
    print("✅ Cross texttestpassed!")
else:
    print("❌ Cross texttestfailed!")
    print(f"   text: {(torch_b3 - crypten_b3).abs().max():.6f}")

# ============================================================================
# test 3: Stack moduletext
# ============================================================================
print("\n[test 3] Stack module - text")
print("-"*70)

t1 = torch.tensor([[1.0, 2.0, 3.0]])
t2 = torch.tensor([[4.0, 5.0, 6.0]])
t3 = torch.tensor([[7.0, 8.0, 9.0]])

# PyTorch
torch_result = torch.stack([t1, t2, t3], dim=-2)

# CrypTen
stack_module = Stack(dim=-2)
crypten_result = stack_module([t1, t2, t3])

print(f"t1: {t1}")
print(f"t2: {t2}")
print(f"t3: {t3}")
print(f"\nPyTorch stack shape: {torch_result.shape}")
print(f"PyTorch result:\n{torch_result}")
print(f"\nCrypTen Stack shape: {crypten_result.shape}")
print(f"CrypTen result:\n{crypten_result}")

if torch.allclose(torch_result, crypten_result, atol=1e-6):
    print("✅ Stack texttestpassed!")
else:
    print("❌ Stack texttestfailed!")
    print(f"   text: {(torch_result - crypten_result).abs().max():.6f}")

# ============================================================================
# test 4: text (Cross + Stack)
# ============================================================================
print("\n[test 4] Cross + Stack - text")
print("-"*70)

# textcomputetext b1, b2, b3
# PyTorch
torch_rotation = torch.stack([b1, b2, torch_b3], dim=-2)

# CrypTen
crypten_rotation = stack_module([b1, b2, crypten_b3])

print(f"b1: {b1}")
print(f"b2: {b2}")
print(f"b3: {torch_b3}")
print(f"\nPyTorch rotation matrix:\n{torch_rotation}")
print(f"\nCrypTen rotation matrix:\n{crypten_rotation}")

if torch.allclose(torch_rotation, crypten_rotation, atol=1e-6):
    print("✅ texttestpassed!")
else:
    print("❌ texttestfailed!")
    print(f"   text: {(torch_rotation - crypten_rotation).abs().max():.6f}")

# ============================================================================
# text
# ============================================================================
print("\n" + "="*70)
print("testtext")
print("="*70)
print("✅ Cross text Stack moduletext!")
print("📝 text:ONNX textconfiguration,textmoduletext")
print("="*70)



