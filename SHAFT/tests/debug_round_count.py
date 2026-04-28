#!/usr/bin/env python3
"""
text Millionaire ReLU textstagetextcommunicationtext
"""

import sys
sys.path.insert(0, './SHAFT')
sys.path.insert(0, './SHAFT/examples/unit-test')

import torch
import crypten
import crypten.communicator as comm
from crypten.mpc import MPCTensor
from crypten.mpc.primitives import ArithmeticSharedTensor

from crypten.mpc.primitives.millionaire import (
    millionaire_msb,
    Dealer,
)
from crypten.mpc.primitives.millionaire.ot_interface import register_ot_protocol
from crypten.mpc.primitives.millionaire.dealer_ot_packed import (
    DealerOTProtocolPacked,
    register_dealer_ot_packed,
)
from crypten.mpc.primitives.binary import BinarySharedTensor
from crypten.mpc.primitives.converters import convert
from crypten.mpc.ptype import ptype as Ptype

from multiprocess_launcher import MultiProcessLauncher


def run_test():
    party = comm.get().get_rank()
    batch_size = 100
    bitwidth = 64
    radix_base = 4

    if party == 0:
        print(f"\n=== textanalysis (batch_size={batch_size}) ===\n")

    # generatetext
    p0_material, p1_material = Dealer.generate_for_millionaire(bitwidth, radix_base, batch_size * 10)
    material = p0_material if party == 0 else p1_material

    # textinput
    torch.manual_seed(42)
    x_plain = torch.randn(batch_size) * 10
    x_enc = crypten.cryptensor(x_plain)
    arith_tensor = x_enc._tensor

    # ===== stage1: Millionaire MSB =====
    protocol = DealerOTProtocolPacked(material.copy())
    register_ot_protocol(protocol)

    comm.get().barrier()
    crypten.reset_communication_stats()

    msb_xor = millionaire_msb(arith_tensor, bitwidth=bitwidth, radix_base=radix_base)

    stats1 = crypten.get_communication_stats()
    comm.get().barrier()

    if party == 0:
        print(f"[1] Millionaire MSB:")
        print(f"    text: {stats1['rounds']}")
        print(f"    communicationtext: {stats1['bytes']/1024:.2f} KB")

    # ===== stage2: B2A text =====
    comm.get().barrier()
    crypten.reset_communication_stats()

    msb_binary = BinarySharedTensor.from_shares(msb_xor.share)
    msb_arith = convert(msb_binary, Ptype.arithmetic, bits=1)

    stats2 = crypten.get_communication_stats()
    comm.get().barrier()

    if party == 0:
        print(f"\n[2] B2A text:")
        print(f"    text: {stats2['rounds']}")
        print(f"    communicationtext: {stats2['bytes']/1024:.2f} KB")

    # ===== stage3: compute sign = 1 - msb (text) =====
    if party == 0:
        one_share = torch.ones_like(msb_arith.share)
    else:
        one_share = torch.zeros_like(msb_arith.share)
    sign_share = one_share - msb_arith.share

    if party == 0:
        print(f"\n[3] sign = 1 - msb (text):")
        print(f"    text: 0")

    # ===== stage4: create sign_mpc (text) =====
    scale = x_enc.encoder.scale
    sign_scaled = sign_share * scale
    sign_mpc = MPCTensor.from_shares(sign_scaled, precision=0)
    sign_mpc.encoder = x_enc.encoder

    if party == 0:
        print(f"\n[4] create sign_mpc (text):")
        print(f"    text: 0")

    # ===== stage5: text x * sign =====
    comm.get().barrier()
    crypten.reset_communication_stats()

    result = x_enc * sign_mpc

    stats5 = crypten.get_communication_stats()
    comm.get().barrier()

    if party == 0:
        print(f"\n[5] text x * sign:")
        print(f"    text: {stats5['rounds']}")
        print(f"    communicationtext: {stats5['bytes']/1024:.2f} KB")

    # ===== total =====
    total_rounds = stats1['rounds'] + stats2['rounds'] + stats5['rounds']
    total_bytes = stats1['bytes'] + stats2['bytes'] + stats5['bytes']

    if party == 0:
        print(f"\n{'='*50}")
        print(f"total:")
        print(f"    text: {total_rounds}")
        print(f"    communicationtext: {total_bytes/1024:.2f} KB")
        print(f"{'='*50}")


def main():
    launcher = MultiProcessLauncher(2, run_test)
    launcher.start()
    launcher.join()


if __name__ == "__main__":
    main()
