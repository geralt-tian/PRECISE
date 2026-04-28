#!/usr/bin/env python3

"""
test GELU RK8 textcommunicationtext

text Python multiprocessing texttwo-partytest,
textcommunicationtext.
"""

import os
import sys
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue


def run_party(rank, world_size, result_queue):
    """runtext party texttest"""
    # text
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = "file:///tmp/crypten_rendezvous_gelu"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29501"

    import crypten
    import crypten.communicator as comm
    from crypten.config import cfg
    from crypten.mpc.primitives import ArithmeticSharedTensor
    from crypten.mpc.primitives.millionaire import setup_dealer_relu_dynamic

    # text crypten
    crypten.init()

    # textcommunicationtext
    cfg.communicator.verbose = True

    # initialize Millionaire protocol (text)
    setup_dealer_relu_dynamic(bitwidth=64, radix_base=4, use_cuda=False)

    if rank == 0:
        print("\n" + "=" * 70)
        print("GELU RK8 communicationtexttest")
        print("=" * 70)

    # createtestinput
    batch_size = 128
    torch.manual_seed(42 + rank)

    # createsecret sharingtextinput
    if rank == 0:
        x_share_0 = torch.randn(batch_size) * 2  # text [-4, 4]
        x_share_0 = (x_share_0 * (1 << 20)).long()  # text
    else:
        x_share_0 = torch.zeros(batch_size, dtype=torch.long)

    comm.get().broadcast(x_share_0, 0)

    if rank == 0:
        my_share = x_share_0.clone()
    else:
        # randomtext
        my_share = torch.randint(-2**30, 2**30, (batch_size,), dtype=torch.long)

    # create MPCTensor
    x_enc = crypten.cryptensor(torch.zeros(batch_size), precision=20)
    x_enc._tensor = ArithmeticSharedTensor.from_shares(my_share, precision=0)
    x_enc._tensor.encoder._scale = 1 << 20

    # ========== test RK8 GELU ==========
    if rank == 0:
        print("\n--- test RK8 GELU ---")

    # text GELU text rk8
    cfg.functions.gelu_method = "rk8"
    cfg.functions.gelu_rk8_tau = 3.5

    # resetcommunicationtext
    comm.get().reset_communication_stats()

    # text GELU
    result = x_enc.gelu()

    # textcommunicationtext
    stats = comm.get().get_communication_stats()

    if rank == 0:
        print(f"\nRK8 GELU communicationtext:")
        print(f"  textcommunicationtext: {stats['rounds']}")
        print(f"  textcommunicationtext: {stats['bytes']}")
        print(f"  communication time: {stats['time']:.4f}s")

    # ========== texttesttextcommunicationtext ==========
    if rank == 0:
        print("\n" + "-" * 50)
        print("texttesttextcommunicationtext:")
        print("-" * 50)

    # textcreateinput
    x_enc2 = crypten.cryptensor(torch.zeros(batch_size), precision=20)
    x_enc2._tensor = ArithmeticSharedTensor.from_shares(my_share.clone(), precision=0)
    x_enc2._tensor.encoder._scale = 1 << 20

    # test 1: text (Beaver)
    comm.get().reset_communication_stats()
    _ = x_enc2 * x_enc2
    stats_mul = comm.get().get_communication_stats()
    if rank == 0:
        print(f"  1. text (x*x): {stats_mul['rounds']} text")

    # test 2: Millionaire comparison (gt)
    from crypten.mpc.primitives.millionaire import millionaire_gt_public

    x_flat = x_enc2._tensor
    scale = x_flat.encoder.scale
    tau = 3.5
    tau_int = int(tau * scale)
    n = x_flat.share.numel()

    # textcomparisoninput
    x_share = x_flat.share
    x_doubled_share = x_share.repeat(2)
    x_doubled = ArithmeticSharedTensor.from_shares(x_doubled_share, precision=0)
    x_doubled.encoder = x_flat.encoder

    tau_doubled = torch.empty(2 * n, dtype=torch.long)
    tau_doubled[:n].fill_(tau_int)
    tau_doubled[n:].fill_(-tau_int)

    comm.get().reset_communication_stats()
    cmp_xor = millionaire_gt_public(x_doubled, tau_doubled, bitwidth=64, radix_base=4, signed=True)
    stats_cmp = comm.get().get_communication_stats()
    if rank == 0:
        print(f"  2. Millionaire comparison (2text): {stats_cmp['rounds']} text")

    # test 3: B2A text
    from crypten.mpc.primitives.binary import BinarySharedTensor
    from crypten.mpc.primitives.converters import convert
    from crypten.mpc.ptype import ptype as Ptype

    cmp_binary = BinarySharedTensor.from_shares(cmp_xor.share, precision=0)

    comm.get().reset_communication_stats()
    cmp_arith = convert(cmp_binary, Ptype.arithmetic, bits=1, precision=0)
    stats_b2a = comm.get().get_communication_stats()
    if rank == 0:
        print(f"  3. B2A text (1-bit): {stats_b2a['rounds']} text")

    # ========== text ==========
    if rank == 0:
        print("\n" + "=" * 70)
        print("RK8 GELU communicationtextanalysistext:")
        print("=" * 70)
        print("""
textanalysis,RK8 GELU textcommunicationtext:

1. Millionaire comparison (text2textcomparison):
   - Leaf OT: 1 text
   - ANDtext: log2(num_digits) text
     text 64-bit, radix_base=4: num_digits = ceil(63/2) = 32
     log2(32) = 5 text
   text: ~6 text

2. B2A text (1-bit):
   - reveal text: 1 text
   text: 1 text

3. textcompute (4text Beaver text):
   - Round 1: s = x * x (1 text)
   - Round 2: s_doubled * right_r2 (1 text)
   - Round 3: B = s2 * (c4 + A) (1 text)
   - Round 4: left_r4 * right_r4 (1 text)
   text: 4 text

texttotal: ~11 text (text)
""")
        print(f"text: {stats['rounds']} text")
        print("=" * 70)

        result_queue.put({
            'total_rounds': stats['rounds'],
            'mul_rounds': stats_mul['rounds'],
            'cmp_rounds': stats_cmp['rounds'],
            'b2a_rounds': stats_b2a['rounds'],
        })

    crypten.uninit()


def main():
    print("=" * 70)
    print("GELU RK8 communicationtexttest")
    print("text IdealOTProtocol(text,texttesttext)")
    print("=" * 70)

    # cleanuptext rendezvous text
    rendezvous_file = "/tmp/crypten_rendezvous_gelu"
    if os.path.exists(rendezvous_file):
        os.remove(rendezvous_file)

    world_size = 2
    result_queue = Queue()

    # createtext
    processes = []
    for rank in range(world_size):
        p = Process(target=run_party, args=(rank, world_size, result_queue))
        p.start()
        processes.append(p)

    # textcomplete
    for p in processes:
        p.join()

    # textresult
    results = result_queue.get()

    print("\n" + "=" * 70)
    print("textresulttext")
    print("=" * 70)
    print(f"RK8 GELU textcommunicationtext: {results['total_rounds']}")
    print(f"  - text: {results['mul_rounds']} text")
    print(f"  - Millionairecomparison: {results['cmp_rounds']} text")
    print(f"  - B2Atext: {results['b2a_rounds']} text")

    return 0


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    sys.exit(main())
