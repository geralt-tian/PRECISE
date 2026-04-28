#!/usr/bin/env python3

"""
textanalysis OT text AND text
"""

import os
import sys
import time
import torch
import multiprocessing as mp
from multiprocessing import Process


def deep_analysis(rank, world_size, result_queue, height, width):
    """textanalysistext"""
    batch_size = height * width

    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file:///tmp/crypten_deep_{batch_size}"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "31800"

    import crypten
    import crypten.communicator as comm

    crypten.init()

    from crypten.mpc.primitives.millionaire.dealer_relu import setup_dealer_relu_dynamic
    from crypten.mpc.primitives.millionaire.ot_interface import get_ot_protocol
    from crypten.mpc.primitives.millionaire.config import MillionaireConfig
    from crypten.mpc.primitives.millionaire.dealer_ot_packed import pack_bits_to_longs, unpack_longs_to_bits

    setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)
    ot = get_ot_protocol()
    config = MillionaireConfig(bitwidth=64, radix_base=4)

    timings = {}
    num_digits = config.num_digits  # 16
    N = config.beta_pow  # 16
    total_ots = num_digits * batch_size  # 32M

    if rank == 0:
        print(f"\n===== textanalysis ({height}×{width} = {batch_size:,}) =====")
        print(f"OT text: {total_ots:,} = {num_digits} digits × {batch_size:,}")
        print(f"text OT text: N = {N}")
        print()

    # 1. testtextrandom generationtext
    gen = torch.Generator()
    gen.manual_seed(42)

    # 1a. OT material random generation (messages: batch × N)
    start = time.perf_counter()
    messages = torch.randint(0, 4, (total_ots, N), dtype=torch.long, generator=gen)
    timings['rand_ot_messages'] = (time.perf_counter() - start) * 1000

    # 1b. OT material random generation (choices: batch)
    start = time.perf_counter()
    choices = torch.randint(0, N, (total_ots,), dtype=torch.long, generator=gen)
    timings['rand_ot_choices'] = (time.perf_counter() - start) * 1000

    # 1c. Triple random generation
    start = time.perf_counter()
    # AND text batch_size × log2(num_digits) text AND = batch_size × 4 text
    # text triple
    total_triples = batch_size * 4  # text
    a = torch.randint(0, 2, (total_triples,), dtype=torch.long, generator=gen)
    b = torch.randint(0, 2, (total_triples,), dtype=torch.long, generator=gen)
    c = a & b
    timings['rand_triple'] = (time.perf_counter() - start) * 1000

    # 2. test XOR text
    mask = 3
    start = time.perf_counter()
    masked = (messages ^ messages) & mask
    timings['xor_mask_2d'] = (time.perf_counter() - start) * 1000

    # 3. testbittext/text
    start = time.perf_counter()
    packed = pack_bits_to_longs(choices, 4)  # 4 bits per choice
    timings['pack_choices'] = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    unpacked = unpack_longs_to_bits(packed, total_ots, 4)
    timings['unpack_choices'] = (time.perf_counter() - start) * 1000

    # 4. test 2D text/text
    start = time.perf_counter()
    from crypten.mpc.primitives.millionaire.dealer_ot_packed import pack_2d_to_longs, unpack_longs_to_2d
    messages_packed = pack_2d_to_longs(messages.to(torch.uint8), 2)  # 2 bits per message
    timings['pack_messages'] = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    messages_unpacked = unpack_longs_to_2d(messages_packed, total_ots, N, 2)
    timings['unpack_messages'] = (time.perf_counter() - start) * 1000

    # 5. test all_gather communication time(text)
    # 5a. text (text choices)
    num_longs = packed.numel()
    start = time.perf_counter()
    _ = comm.get().all_gather(packed)
    timings['comm_small'] = (time.perf_counter() - start) * 1000

    # 5b. text (text messages)
    num_longs_big = messages_packed.numel()
    start = time.perf_counter()
    _ = comm.get().all_gather(messages_packed)
    timings['comm_big'] = (time.perf_counter() - start) * 1000

    # 6. test gather text
    start = time.perf_counter()
    batch_indices = torch.arange(total_ots)
    selected = messages[batch_indices, choices.long()]
    timings['gather_index'] = (time.perf_counter() - start) * 1000

    # 7. testtext batch_one_out_of_n_ot(text OT text)
    sender_msgs = torch.randint(0, 4, (total_ots, N), dtype=torch.uint8)
    receiver_choices = torch.randint(0, N, (total_ots,), dtype=torch.long)

    ot.reset_indices()
    start = time.perf_counter()
    if rank == 0:
        _ = ot.batch_one_out_of_n_ot(sender_msgs, None, N, 2, is_sender=True)
    else:
        _ = ot.batch_one_out_of_n_ot(None, receiver_choices, N, 2, is_sender=False)
    timings['full_ot'] = (time.perf_counter() - start) * 1000

    # 8. test batch_bit_and
    x = torch.randint(0, 2, (batch_size,), dtype=torch.uint8)
    y = torch.randint(0, 2, (batch_size,), dtype=torch.uint8)

    ot.reset_indices()
    start = time.perf_counter()
    _ = ot.batch_bit_and(x, y, bitwidth=1)
    timings['batch_and'] = (time.perf_counter() - start) * 1000

    if rank == 0:
        print("=" * 70)
        print("time breakdown:")
        print("=" * 70)

        print("\n[random generation]")
        print(f"  OT messages ({total_ots:,} × {N}): {timings['rand_ot_messages']:.2f} ms")
        print(f"  OT choices ({total_ots:,}): {timings['rand_ot_choices']:.2f} ms")
        print(f"  Triple ({total_triples:,}): {timings['rand_triple']:.2f} ms")

        print("\n[text]")
        print(f"  XOR + Mask (2D): {timings['xor_mask_2d']:.2f} ms")
        print(f"  Gather text: {timings['gather_index']:.2f} ms")

        print("\n[bittext/text]")
        print(f"  Pack choices: {timings['pack_choices']:.2f} ms")
        print(f"  Unpack choices: {timings['unpack_choices']:.2f} ms")
        print(f"  Pack messages: {timings['pack_messages']:.2f} ms")
        print(f"  Unpack messages: {timings['unpack_messages']:.2f} ms")

        print("\n[communication]")
        print(f"  Small ({num_longs:,} longs = {num_longs*8/1024:.1f} KB): {timings['comm_small']:.2f} ms")
        print(f"  Big ({num_longs_big:,} longs = {num_longs_big*8/1024/1024:.1f} MB): {timings['comm_big']:.2f} ms")

        print("\n[text]")
        print(f"  text OT ({total_ots:,} text): {timings['full_ot']:.2f} ms")
        print(f"  text AND ({batch_size:,} text): {timings['batch_and']:.2f} ms")

        # estimatetext OT text
        ot_compute = timings['rand_ot_messages'] + timings['rand_ot_choices'] + \
                     timings['xor_mask_2d'] + timings['gather_index'] + \
                     timings['pack_messages'] + timings['unpack_messages'] + \
                     timings['pack_choices'] + timings['unpack_choices']

        print("\n" + "=" * 70)
        print("OT textestimate:")
        print("=" * 70)
        print(f"  random generation: {timings['rand_ot_messages'] + timings['rand_ot_choices']:.2f} ms")
        print(f"  text: {timings['xor_mask_2d'] + timings['gather_index']:.2f} ms")
        print(f"  text/text: {timings['pack_messages'] + timings['unpack_messages'] + timings['pack_choices'] + timings['unpack_choices']:.2f} ms")
        print(f"  communication: ~{timings['comm_small'] + timings['comm_big']:.2f} ms")
        print(f"  computetexttotal: {ot_compute:.2f} ms")
        print(f"  text OT text: {timings['full_ot']:.2f} ms")
        print(f"  text(text): {timings['full_ot'] - ot_compute - timings['comm_small']:.2f} ms")

    result_queue.put((rank, timings))


def main():
    print("=" * 80)
    print("textbottleneckanalysis - text")
    print("=" * 80)

    height, width = 10044, 200
    batch_size = height * width

    rendezvous_file = f"/tmp/crypten_deep_{batch_size}"
    if os.path.exists(rendezvous_file):
        os.remove(rendezvous_file)

    world_size = 2
    result_queue = mp.Queue()

    processes = []
    for rank in range(world_size):
        p = Process(target=deep_analysis,
                   args=(rank, world_size, result_queue, height, width))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=600)

    results = {}
    while not result_queue.empty():
        rank, data = result_queue.get()
        results[rank] = data

    if 0 in results:
        timings = results[0]

        print("\n" + "=" * 80)
        print("text")
        print("=" * 80)

        rand_time = timings['rand_ot_messages'] + timings['rand_ot_choices'] + timings['rand_triple']
        tensor_ops = timings['xor_mask_2d'] + timings['gather_index']
        pack_unpack = timings['pack_messages'] + timings['unpack_messages'] + \
                      timings['pack_choices'] + timings['unpack_choices']
        comm_time = timings['comm_small'] + timings['comm_big']

        total_compute = rand_time + tensor_ops + pack_unpack

        print(f"\ntextbottlenecktext **compute** textcommunication:")
        print(f"  random generation: {rand_time:.2f} ms")
        print(f"  text: {tensor_ops:.2f} ms")
        print(f"  text/text: {pack_unpack:.2f} ms")
        print(f"  communication: {comm_time:.2f} ms")
        print(f"\n  compute/communicationtext: {total_compute/comm_time:.1f}x")

        print(f"\ntext:")
        print(f"  - Millionaire protocoltext {16 * batch_size:,} text OT")
        print(f"  - text OT generate 16 text (N=16)")
        print(f"  - textgenerate {16 * batch_size * 16:,} textrandomtext!")
        print(f"  - Python + PyTorch random generationtextbottleneck")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
