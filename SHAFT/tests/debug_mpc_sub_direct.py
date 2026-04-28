#!/usr/bin/env python3
"""texttestMPCtextprecision"""
import pathlib

import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'examples' / 'unit-test'))

import torch
import crypten
from crypten.config import cfg
from crypten.mpc.primitives import ArithmeticSharedTensor
from multiprocess_launcher import MultiProcessLauncher

def main():
    crypten.init()

    if crypten.comm.get().get_rank() == 0:
        print("=" * 70)
        print("MPC texttest")
        print("=" * 70)

    # testtext
    test_cases = [
        (2.5, 4.499985),  # delta ≈ -1.999985 (text)
        (2.5, 4.5),      # delta = -2.0 (text)
        (2.5, 3.5),      # delta = -1.0 (text)
        (2.5, 2.5),      # delta = 0.0
        (2.5, 1.5),      # delta = 1.0 (text)
    ]

    for a_val, b_val in test_cases:
        expected = a_val - b_val

        # text1: text crypten.cryptensor (text)
        a_enc = crypten.cryptensor(torch.tensor([a_val]))
        b_enc = crypten.cryptensor(torch.tensor([b_val]))
        result1 = (a_enc - b_enc).get_plain_text()[0].item()

        # text2: text ArithmeticSharedTensor (text src=0)
        a_ast = ArithmeticSharedTensor(torch.tensor([a_val]), src=0)
        b_ast = ArithmeticSharedTensor(torch.tensor([b_val]), src=0)
        result2 = (a_ast - b_ast).get_plain_text()[0].item()

        # text3: textcrypten.cryptensor,textArithmeticSharedTensor
        a_enc2 = crypten.cryptensor(torch.tensor([a_val]))
        b_ast2 = ArithmeticSharedTensor(torch.tensor([b_val]), src=0)
        result3 = (a_enc2 - b_ast2).get_plain_text()[0].item()

        err1 = result1 - expected
        err2 = result2 - expected
        err3 = result3 - expected

        if crypten.comm.get().get_rank() == 0:
            print(f"\na={a_val}, b={b_val}, expected={expected:.6f}")
            print(f"  cryptensor - cryptensor:     {result1:.6f} (err={err1:.6f})")
            print(f"  AST(src=0) - AST(src=0):     {result2:.6f} (err={err2:.6f})")
            print(f"  cryptensor - AST(src=0):     {result3:.6f} (err={err3:.6f})")

    # testtextsrctexteffect
    if crypten.comm.get().get_rank() == 0:
        print(f"\n" + "=" * 70)
        print("testtext src texteffect")
        print("=" * 70)

    a_val, b_val = 2.5, 4.499985
    expected = a_val - b_val

    # src=0 for both
    a_ast0 = ArithmeticSharedTensor(torch.tensor([a_val]), src=0)
    b_ast0 = ArithmeticSharedTensor(torch.tensor([b_val]), src=0)
    result_00 = (a_ast0 - b_ast0).get_plain_text()[0].item()

    # src=1 for b only
    a_ast0_2 = ArithmeticSharedTensor(torch.tensor([a_val]), src=0)
    b_ast1 = ArithmeticSharedTensor(torch.tensor([b_val]), src=1)
    result_01 = (a_ast0_2 - b_ast1).get_plain_text()[0].item()

    if crypten.comm.get().get_rank() == 0:
        print(f"\na={a_val}, b={b_val}, expected={expected:.6f}")
        print(f"  a(src=0) - b(src=0): {result_00:.6f} (err={result_00 - expected:.6f})")
        print(f"  a(src=0) - b(src=1): {result_01:.6f} (err={result_01 - expected:.6f})")

    # textsharestext
    if crypten.comm.get().get_rank() == 0:
        print(f"\n" + "=" * 70)
        print("text shares text")
        print("=" * 70)

    a_val, b_val = 2.5, 4.499985
    a_t = torch.tensor([a_val])
    b_t = torch.tensor([b_val])

    a_enc = ArithmeticSharedTensor(a_t, src=0)
    b_enc = ArithmeticSharedTensor(b_t, src=0)

    # textpartytextshare
    a_share = a_enc.share[0].item()
    b_share = b_enc.share[0].item()

    # text
    scale = 65536  # 2^16
    a_encoded = int(a_val * scale)
    b_encoded = int(b_val * scale)

    if crypten.comm.get().get_rank() == 0:
        print(f"\ntext rank {crypten.comm.get().get_rank()}")
        print(f"a text share: {a_share}")
        print(f"b text share: {b_share}")
        print(f"text a text: {a_encoded}")
        print(f"text b text: {b_encoded}")

        # computedeltatextshare
        delta_share = a_share - b_share
        print(f"delta text share (a_share - b_share): {delta_share}")

    # textresulttextshare
    delta = a_enc - b_enc

    delta_share_after = delta.share[0].item()
    delta_result = delta.get_plain_text()[0].item()

    if crypten.comm.get().get_rank() == 0:
        print(f"text delta text share: {delta_share_after}")
        print(f"delta.get_plain_text(): {delta_result}")

if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, main)
    launcher.start()
    launcher.join()
    launcher.terminate()
