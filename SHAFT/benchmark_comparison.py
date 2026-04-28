#!/usr/bin/env python3
"""
Millionaire comparisonprotocoltexttest

correcttextoffline/onlinestage:
- offlinestage: Dealer textcompute (textonline timetextcommunication)
- onlinestage: textcomparisonprotocol (textcommunication)
"""

import os
import sys
import time
import random
import torch
import multiprocessing as mp
from multiprocessing import Process, Queue
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class BenchmarkResult:
    """texttestresult"""
    num_comparisons: int
    online_time_ms: float
    online_comm_bytes: int  # onlinecommunicationtext
    offline_comm_bytes: int  # offlinecommunicationtext (Dealer text)
    correct_count: int


class CommunicationTracker:
    """communicationtext"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.bytes_sent = 0
        self.bytes_received = 0

    def add_send(self, num_elements: int, bits_per_element: int):
        """textdatatext"""
        self.bytes_sent += (num_elements * bits_per_element + 7) // 8

    def add_recv(self, num_elements: int, bits_per_element: int):
        """textdatatext"""
        self.bytes_received += (num_elements * bits_per_element + 7) // 8

    def total_bytes(self):
        return self.bytes_sent + self.bytes_received


def calculate_offline_communication(bitwidth: int, radix_base: int, num_comparisons: int) -> int:
    """
    computeofflinestage Dealer textcommunicationtext

    text:
    - Beaver Triples: 3 bits/triple × num_triples
    - Random OT (P0): N × msg_bits × num_ot
    - Random OT (P1): (log_N + msg_bits) × num_ot
    """
    import math

    num_digits = math.ceil((bitwidth - 1) / radix_base)
    N = 1 << radix_base
    log_N = radix_base
    msg_bits = 2

    # AND text triple text
    num_and_per_compare = 2 * num_digits - 2
    num_triples = num_and_per_compare * num_comparisons

    # Leaf OT text
    num_ot = num_digits * num_comparisons

    # P0 text
    p0_triples_bits = num_triples * 3  # a0, b0, c0 text 1 bit
    p0_ot_bits = num_ot * N * msg_bits  # N text,text msg_bits
    p0_total_bits = p0_triples_bits + p0_ot_bits

    # P1 text
    p1_triples_bits = num_triples * 3
    p1_ot_bits = num_ot * (log_N + msg_bits)  # choice + selected
    p1_total_bits = p1_triples_bits + p1_ot_bits

    # textofflinecommunication (text)
    total_bits = p0_total_bits + p1_total_bits
    return (total_bits + 7) // 8  # text


def calculate_online_communication(bitwidth: int, radix_base: int, num_comparisons: int) -> int:
    """
    computeonlinestagetextcommunicationtext

    textcomparison:
    - Leaf OT: P1→P0: num_digits × log_N bits (delta)
               P0→P1: num_digits × N × msg_bits bits (masked)
    - AND Tree: text AND text all_gather 2 bits/text
    """
    import math

    num_digits = math.ceil((bitwidth - 1) / radix_base)
    N = 1 << radix_base
    log_N = radix_base
    msg_bits = 2

    # Leaf OT communication
    leaf_ot_p1_to_p0 = num_digits * log_N  # delta
    leaf_ot_p0_to_p1 = num_digits * N * msg_bits  # masked messages

    # AND Tree communication (text AND: text 1 bit d text 1 bit e)
    num_and_per_compare = 2 * num_digits - 2
    and_comm_per_party = num_and_per_compare * 2  # d text e

    # textcomparisontextcommunication (bits)
    per_compare_bits = leaf_ot_p1_to_p0 + leaf_ot_p0_to_p1 + and_comm_per_party * 2

    total_bits = per_compare_bits * num_comparisons
    return (total_bits + 7) // 8


def run_benchmark_worker(
    rank: int,
    world_size: int,
    dealer_materials: dict,
    test_cases: List[Tuple[int, int]],
    bitwidth: int,
    result_queue: Queue
):
    """
    texttest worker

    text: dealer_materials textgenerate,textonlinestage
    """
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = "file:///tmp/crypten_benchmark"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29600"

    import crypten
    import crypten.communicator as comm
    from crypten.mpc.primitives import ArithmeticSharedTensor
    from crypten.mpc.primitives.millionaire.ot_interface import register_ot_protocol
    from crypten.mpc.primitives.millionaire.dealer_ot_packed import DealerOTProtocolPacked
    from crypten.mpc.primitives.millionaire.millionaire_compare import millionaire_lt

    crypten.init()

    # textcomputetext (offlinestagetextcomplete)
    material = dealer_materials[rank]
    protocol = DealerOTProtocolPacked(material)
    register_ot_protocol(protocol)

    # synchronize,text
    comm.get().barrier()

    # ============ onlinestagestart (text) ============
    online_start = time.perf_counter()

    results = []
    for i, (x_val, y_val) in enumerate(test_cases):
        protocol.reset_indices()

        # secret sharing (P0 text,P1 text 0)
        if rank == 0:
            x_share = torch.tensor([x_val], dtype=torch.long)
            y_share = torch.tensor([y_val], dtype=torch.long)
        else:
            x_share = torch.zeros(1, dtype=torch.long)
            y_share = torch.zeros(1, dtype=torch.long)

        x = ArithmeticSharedTensor.from_shares(x_share, precision=0)
        y = ArithmeticSharedTensor.from_shares(y_share, precision=0)

        # textcomparison
        lt_result = millionaire_lt(x, y, bitwidth=bitwidth, radix_base=4, unsigned=False)

        # textresult
        lt_all = comm.get().all_reduce(lt_result.share.clone())
        lt_final = (lt_all % 2).item()

        results.append((x_val, y_val, lt_final))

    # synchronize,textcomplete
    comm.get().barrier()

    # ============ onlinestagetext ============
    online_end = time.perf_counter()
    online_time_ms = (online_end - online_start) * 1000

    # verifycorrecttext
    correct_count = 0
    for x_val, y_val, result in results:
        expected = 1 if x_val < y_val else 0
        if result == expected:
            correct_count += 1

    result_queue.put({
        'rank': rank,
        'online_time_ms': online_time_ms,
        'correct_count': correct_count,
        'num_comparisons': len(test_cases)
    })


def run_benchmark(
    test_cases: List[Tuple[int, int]],
    bitwidth: int = 64,
    radix_base: int = 4
) -> BenchmarkResult:
    """
    runtexttest

    correcttextoffline/onlinestage
    """
    sys.path.insert(0, './SHAFT')
    from crypten.mpc.primitives.millionaire.dealer_ot import Dealer

    num_comparisons = len(test_cases)

    # ============ offlinestage (text) ============
    # Dealer generatetextcomputetext
    p0_material, p1_material = Dealer.generate_for_millionaire(
        bitwidth, radix_base, num_comparisons * 2  # text
    )
    dealer_materials = {0: p0_material, 1: p1_material}

    # computeofflinecommunicationtext
    offline_comm_bytes = calculate_offline_communication(bitwidth, radix_base, num_comparisons)

    # computeonlinecommunicationtext (text)
    online_comm_bytes = calculate_online_communication(bitwidth, radix_base, num_comparisons)

    # cleanup rendezvous text
    rendezvous = "/tmp/crypten_benchmark"
    if os.path.exists(rendezvous):
        os.remove(rendezvous)

    # ============ onlinestage (text) ============
    result_queue = mp.Queue()

    processes = []
    for rank in range(2):
        p = Process(
            target=run_benchmark_worker,
            args=(rank, 2, dealer_materials, test_cases, bitwidth, result_queue)
        )
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=600)

    # textresult
    results = {}
    while not result_queue.empty():
        r = result_queue.get()
        results[r['rank']] = r

    if 0 not in results or 1 not in results:
        raise RuntimeError("Worker textfailed")

    # textonline time
    online_time_ms = (results[0]['online_time_ms'] + results[1]['online_time_ms']) / 2
    correct_count = results[0]['correct_count']

    return BenchmarkResult(
        num_comparisons=num_comparisons,
        online_time_ms=online_time_ms,
        online_comm_bytes=online_comm_bytes,
        offline_comm_bytes=offline_comm_bytes,
        correct_count=correct_count
    )


def generate_test_cases(n: int, max_abs_sum: int) -> List[Tuple[int, int]]:
    """generatetext |x| + |y| < max_abs_sum texttesttext"""
    cases = []
    for _ in range(n):
        total = random.randint(0, max_abs_sum - 1)
        abs_x = random.randint(0, total)
        abs_y = total - abs_x
        x = abs_x if random.random() < 0.5 else -abs_x
        y = abs_y if random.random() < 0.5 else -abs_y
        cases.append((x, y))
    return cases


def main():
    mp.set_start_method('spawn', force=True)

    print("=" * 80)
    print("Millionaire comparisonprotocoltexttest")
    print("correcttextoffline/onlinestage")
    print("=" * 80)

    bitwidth = 64
    radix_base = 4
    max_abs_sum = 1 << 63

    print(f"\nconfiguration:")
    print(f"  bittext: {bitwidth} bits")
    print(f"  Radix base: {radix_base}")
    print(f"  Digits: {(bitwidth - 1 + radix_base - 1) // radix_base}")

    # texttest
    test_sizes = [100, 500, 1000]

    print(f"\n{'='*80}")
    print(f"{'testtext':^15} | {'online time':^15} | {'onlinecommunication':^15} | {'offlinecommunication':^15} | {'correcttext':^10}")
    print(f"{'='*80}")

    random.seed(42)

    for n in test_sizes:
        test_cases = generate_test_cases(n, max_abs_sum)

        try:
            result = run_benchmark(test_cases, bitwidth, radix_base)

            accuracy = result.correct_count / result.num_comparisons * 100
            time_per_cmp = result.online_time_ms / result.num_comparisons
            online_comm_per_cmp = result.online_comm_bytes / result.num_comparisons
            offline_comm_per_cmp = result.offline_comm_bytes / result.num_comparisons

            print(f"{n:^15} | {result.online_time_ms:>10.2f} ms | "
                  f"{result.online_comm_bytes:>10} B | "
                  f"{result.offline_comm_bytes:>10} B | "
                  f"{accuracy:>8.1f}%")

        except Exception as e:
            print(f"{n:^15} | {'ERROR':^15} | {str(e)[:30]}")

    print(f"{'='*80}")

    # detailed analysis
    print(f"\ndetailed analysis (textcomparison):")

    n = 100
    test_cases = generate_test_cases(n, max_abs_sum)
    result = run_benchmark(test_cases, bitwidth, radix_base)

    time_per_cmp = result.online_time_ms / result.num_comparisons
    online_comm_per_cmp = result.online_comm_bytes / result.num_comparisons
    offline_comm_per_cmp = result.offline_comm_bytes / result.num_comparisons

    print(f"  online time: {time_per_cmp:.4f} ms/comparison")
    print(f"  onlinecommunication: {online_comm_per_cmp:.1f} bytes/comparison = {online_comm_per_cmp * 8:.0f} bits/comparison")
    print(f"  offlinecommunication: {offline_comm_per_cmp:.1f} bytes/comparison = {offline_comm_per_cmp * 8:.0f} bits/comparison")
    print(f"  textcommunication:   {online_comm_per_cmp + offline_comm_per_cmp:.1f} bytes/comparison")

    # communicationtext
    import math
    num_digits = math.ceil((bitwidth - 1) / radix_base)
    N = 1 << radix_base

    print(f"\ncommunicationtext (64bitcomparison, radix={radix_base}, digits={num_digits}):")
    print(f"  onlinestage:")
    print(f"    Leaf OT delta:  {num_digits} × {radix_base} = {num_digits * radix_base} bits")
    print(f"    Leaf OT masked: {num_digits} × {N} × 2 = {num_digits * N * 2} bits")
    print(f"    AND Tree:       ~{2 * num_digits - 2} × 2 × 2 = ~{(2*num_digits-2)*4} bits")
    print(f"  offlinestage:")
    num_and = 2 * num_digits - 2
    print(f"    Beaver Triples: {num_and} × 3 × 2 = {num_and * 6} bits (text)")
    print(f"    Random OT P0:   {num_digits} × {N} × 2 = {num_digits * N * 2} bits")
    print(f"    Random OT P1:   {num_digits} × ({radix_base} + 2) = {num_digits * (radix_base + 2)} bits")


if __name__ == "__main__":
    main()
