#!/usr/bin/env python3
"""
ReLU texttime breakdown - analysistextstagetext
"""

import sys
sys.path.insert(0, './SHAFT')
sys.path.insert(0, './SHAFT/examples/unit-test')

import torch
import time
import crypten
import crypten.communicator as comm
from crypten.mpc.primitives.millionaire import Dealer, setup_dealer_relu
from crypten.mpc.primitives.millionaire.millionaire_compare import millionaire_msb
from crypten.mpc.primitives import ArithmeticSharedTensor
from crypten.mpc.primitives.binary import BinarySharedTensor
from crypten.mpc.primitives.converters import convert
from crypten.mpc.ptype import ptype as Ptype
from multiprocess_launcher import MultiProcessLauncher


def run():
    party = comm.get().get_rank()
    batch_size = 10000
    bitwidth = 64
    radix_base = 4

    torch.manual_seed(42)
    x_plain = torch.randn(batch_size) * 10

    # generatetext
    p0, p1 = Dealer.generate_for_relu_packed(bitwidth, radix_base, batch_size)
    mat = p0 if party == 0 else p1
    setup_dealer_relu(mat, bitwidth, radix_base)

    # text
    x = crypten.cryptensor(x_plain)
    arith_tensor = x._tensor

    # ===== textstagetext =====
    comm.get().barrier()

    # 1. Millionaire MSB
    crypten.reset_communication_stats()
    start = time.time()
    msb_xor = millionaire_msb(arith_tensor, bitwidth=bitwidth, radix_base=radix_base)
    msb_time = time.time() - start
    msb_stats = crypten.get_communication_stats()

    comm.get().barrier()

    # 2. B2A text
    crypten.reset_communication_stats()
    start = time.time()
    msb_binary = BinarySharedTensor.from_shares(msb_xor.share)
    msb_arith = convert(msb_binary, Ptype.arithmetic, bits=1)
    msb_arith_share = msb_arith.share
    b2a_time = time.time() - start
    b2a_stats = crypten.get_communication_stats()

    comm.get().barrier()

    # 3. Sign compute
    start = time.time()
    if party == 0:
        one_share = torch.ones_like(msb_arith_share)
    else:
        one_share = torch.zeros_like(msb_arith_share)
    sign_share = one_share - msb_arith_share
    sign_time = time.time() - start

    # 4. text
    from crypten.mpc import MPCTensor
    scale = x.encoder.scale
    sign_scaled = sign_share * scale
    sign_mpc = MPCTensor.from_shares(sign_scaled, precision=0)
    sign_mpc.encoder = x.encoder

    crypten.reset_communication_stats()
    start = time.time()
    result = x * sign_mpc
    mul_time = time.time() - start
    mul_stats = crypten.get_communication_stats()

    # ===== outputresult =====
    if party == 0:
        total_time = msb_time + b2a_time + sign_time + mul_time
        print("=" * 60)
        print(f"ReLU time breakdown (batch={batch_size})")
        print("=" * 60)
        print(f"\n1. Millionaire MSB:")
        print(f"   text: {msb_time*1000:.2f} ms ({msb_time/total_time*100:.1f}%)")
        print(f"   communication: {msb_stats['bytes']/1024:.2f} KB, {msb_stats['rounds']} text")

        print(f"\n2. B2A text:")
        print(f"   text: {b2a_time*1000:.2f} ms ({b2a_time/total_time*100:.1f}%)")
        print(f"   communication: {b2a_stats['bytes']/1024:.2f} KB, {b2a_stats['rounds']} text")

        print(f"\n3. Sign compute:")
        print(f"   text: {sign_time*1000:.2f} ms ({sign_time/total_time*100:.1f}%)")
        print(f"   communication: 0 KB (text)")

        print(f"\n4. text:")
        print(f"   text: {mul_time*1000:.2f} ms ({mul_time/total_time*100:.1f}%)")
        print(f"   communication: {mul_stats['bytes']/1024:.2f} KB, {mul_stats['rounds']} text")

        print(f"\ntotal: {total_time*1000:.2f} ms")
        print("=" * 60)


def main():
    launcher = MultiProcessLauncher(2, run)
    launcher.start()
    launcher.join()


if __name__ == "__main__":
    main()
