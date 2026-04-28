#!/usr/bin/env python3

"""
Compare functioncomparisontext

comparison Millionaire Compare text CrypTen Compare text
testtext: 2^10, 2^14, 2^18
text: communicationtext,communicationtext,total time
"""

import os
import sys
import time
import torch
import multiprocessing as mp
from multiprocessing import Process


class CommTracker:
    """communicationtext"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.bytes_sent = 0
        self.bytes_recv = 0
        self.send_count = 0
        self.recv_count = 0

    def add_send(self, tensor):
        self.bytes_sent += tensor.numel() * tensor.element_size()
        self.send_count += 1

    def add_recv(self, tensor):
        self.bytes_recv += tensor.numel() * tensor.element_size()
        self.recv_count += 1

    def get_stats(self):
        return {
            'bytes_sent': self.bytes_sent,
            'bytes_recv': self.bytes_recv,
            'total_bytes': self.bytes_sent + self.bytes_recv,
            'send_count': self.send_count,
            'recv_count': self.recv_count,
            'rounds': self.send_count  # textcommunicationtext
        }


def run_comparison_test(rank, world_size, result_queue, batch_size, method, use_cuda=False):
    """runtextcomparisontest"""
    # text CrypTen text
    import sys
    sys.path.insert(0, './SHAFT')

    # text __torch_function__ text
    import warnings
    warnings.filterwarnings('ignore', message='.*__torch_function__.*')

    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file:///tmp/crypten_compare_{batch_size}_{method}_{use_cuda}"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(33000 + batch_size % 1000)

    import crypten
    import crypten.communicator as comm
    from crypten import cfg

    crypten.init()

    from crypten.mpc import MPCTensor

    if method == 'millionaire':
        from crypten.mpc.primitives.millionaire.dealer_relu import setup_dealer_relu_dynamic
        from crypten.mpc.primitives.millionaire.millionaire_compare import millionaire_lt
        from crypten.mpc.primitives import ArithmeticSharedTensor
        from crypten.mpc.primitives.binary import BinarySharedTensor
        from crypten.mpc.primitives.converters import _B2A
        setup_dealer_relu_dynamic(bitwidth=64, radix_base=4, use_cuda=use_cuda)

    if rank == 0:
        mode = f"{method}" + ("+CUDA" if use_cuda else "")
        print(f"  test {mode}, batch_size={batch_size:,}...")

    # synchronize
    comm.get().barrier()

    # textdata
    device = 'cuda' if use_cuda and torch.cuda.is_available() else 'cpu'

    if method == 'original':
        # text CrypTen text MPCTensor
        x_plain = torch.randint(-1000, 1000, (batch_size,), dtype=torch.float, device=device)
        y_plain = torch.randint(-1000, 1000, (batch_size,), dtype=torch.float, device=device)

        # warmup - text
        x_small = crypten.cryptensor(x_plain[:100], src=0)
        y_small = crypten.cryptensor(y_plain[:100], src=0)
        _ = x_small < y_small

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        comm.get().barrier()

        # reset CrypTen text
        comm.get().reset_communication_stats()

        # texttest - textdata(text)
        x = crypten.cryptensor(x_plain, src=0)
        y = crypten.cryptensor(y_plain, src=0)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        comm.get().barrier()

        # resettext(textcomparisontext)
        comm.get().reset_communication_stats()

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        start = time.perf_counter()

        result = x < y

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        total_time = (time.perf_counter() - start) * 1000

        # text CrypTen text
        comm_stats = comm.get().get_communication_stats()

    else:
        # Millionaire text ArithmeticSharedTensor
        x_share = torch.randint(-2**30, 2**30, (batch_size,), dtype=torch.long, device=device)
        y_share = torch.randint(-2**30, 2**30, (batch_size,), dtype=torch.long, device=device)

        x = ArithmeticSharedTensor.from_shares(x_share, precision=0)
        y = ArithmeticSharedTensor.from_shares(y_share, precision=0)

        # warmup(includes B2A)
        x_small = ArithmeticSharedTensor.from_shares(x_share[:100], precision=0)
        y_small = ArithmeticSharedTensor.from_shares(y_share[:100], precision=0)
        cmp_result = millionaire_lt(x_small, y_small, bitwidth=64, radix_base=4)
        # B2A text:millionaire return XOR text,text BinarySharedTensor
        binary_result = BinarySharedTensor.from_shares(cmp_result.share, src=comm.get().get_rank())
        _ = _B2A(binary_result, precision=0, bits=1)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        comm.get().barrier()

        # reset CrypTen text
        comm.get().reset_communication_stats()

        # texttest
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        start = time.perf_counter()

        result = millionaire_lt(x, y, bitwidth=64, radix_base=4)
        # B2A text:millionaire return XOR text,text BinarySharedTensor
        binary_result = BinarySharedTensor.from_shares(result.share, src=comm.get().get_rank())
        result = _B2A(binary_result, precision=0, bits=1)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        total_time = (time.perf_counter() - start) * 1000

        # text CrypTen text
        comm_stats = comm.get().get_communication_stats()

    if rank == 0:
        result_queue.put({
            'method': method,
            'use_cuda': use_cuda,
            'batch_size': batch_size,
            'total_time_ms': total_time,
            'total_bytes_MB': comm_stats['bytes'] / (1024 * 1024),
            'comm_rounds': comm_stats['rounds']
        })


def run_single_test(batch_size, method, use_cuda=False):
    """runtexttest"""
    # cleanup
    path = f"/tmp/crypten_compare_{batch_size}_{method}_{use_cuda}"
    if os.path.exists(path):
        os.remove(path)

    result_queue = mp.Queue()
    processes = []

    for rank in range(2):
        p = Process(target=run_comparison_test,
                   args=(rank, 2, result_queue, batch_size, method, use_cuda))
        processes.append(p)
        p.start()

    for p in processes:
        p.join(timeout=600)

    if not result_queue.empty():
        return result_queue.get()
    return None


def format_mb(mb):
    """text MB text"""
    return f"{mb:.4f} MB"


def main():
    print("=" * 90)
    print("Compare functioncomparisontext")
    print("=" * 90)
    print()

    # testtext
    batch_sizes = [2**10,2**11,2**12,2**13, 2**14,2**15,2**16,2**17, 2**18 , 2**19, 2**20]

    # testtext - texttest CUDA text
    methods = [
        ('original', True),       # text CrypTen (text B2A text)
        ('millionaire', True),    # Millionaire CUDA
    ]

    results = []

    for batch_size in batch_sizes:
        print(f"\n{'='*70}")
        print(f"testtext: 2^{int(torch.log2(torch.tensor(batch_size)).item())} = {batch_size:,}")
        print(f"{'='*70}")

        for method, use_cuda in methods:
            result = run_single_test(batch_size, method, use_cuda)
            if result:
                results.append(result)

    # textresulttext
    print("\n" + "=" * 100)
    print("resulttext")
    print("=" * 100)

    print(f"\n{'text':<12} {'text':<20} {'text(ms)':<12} {'communicationtext':<15} {'communicationtext':<10}")
    print("-" * 100)

    # text
    for batch_size in batch_sizes:
        batch_results = [r for r in results if r['batch_size'] == batch_size]
        for r in batch_results:
            method_name = r['method']
            if r['use_cuda']:
                method_name += "+CUDA"

            print(f"{batch_size:<12,} {method_name:<20} {r['total_time_ms']:<12.2f} "
                  f"{format_mb(r['total_bytes_MB']):<15} {r['comm_rounds']:<10}")
        print()

    # computespeedup
    print("\n" + "=" * 100)
    print("speedupcomparison")
    print("=" * 100)

    print(f"\n{'text':<12} {'Original':<15} {'Millionaire':<15} {'speedup':<12}")
    print("-" * 60)

    for batch_size in batch_sizes:
        batch_results = {(r['method'], r['use_cuda']): r for r in results if r['batch_size'] == batch_size}

        orig = batch_results.get(('original', True))
        mill = batch_results.get(('millionaire', True))

        orig_time = orig['total_time_ms'] if orig else 0
        mill_time = mill['total_time_ms'] if mill else 0

        speedup = orig_time / mill_time if mill_time > 0 and orig_time > 0 else 0

        print(f"{batch_size:<12,} {orig_time:<15.2f} {mill_time:<15.2f} {speedup:<12.2f}x")

    # communicationtextcomparison
    print("\n" + "=" * 100)
    print("communicationtextcomparison")
    print("=" * 100)

    print(f"\n{'text':<12} {'Original':<18} {'Millionaire':<18} {'text':<12}")
    print("-" * 70)

    for batch_size in batch_sizes:
        batch_results = {(r['method'], r['use_cuda']): r for r in results if r['batch_size'] == batch_size}

        orig = batch_results.get(('original', True))
        mill = batch_results.get(('millionaire', True))

        orig_mb = orig['total_bytes_MB'] if orig else 0
        mill_mb = mill['total_bytes_MB'] if mill else 0

        save_pct = (1 - mill_mb / orig_mb) * 100 if orig_mb > 0 else 0

        print(f"{batch_size:<12,} {format_mb(orig_mb):<18} {format_mb(mill_mb):<18} {save_pct:<12.1f}%")

    # communicationtextcomparison
    print("\n" + "=" * 100)
    print("communicationtextcomparison")
    print("=" * 100)

    print(f"\n{'text':<12} {'Original':<15} {'Millionaire':<15}")
    print("-" * 50)

    for batch_size in batch_sizes:
        batch_results = {(r['method'], r['use_cuda']): r for r in results if r['batch_size'] == batch_size}

        orig = batch_results.get(('original', True))
        mill = batch_results.get(('millionaire', True))

        orig_rounds = orig['comm_rounds'] if orig else 0
        mill_rounds = mill['comm_rounds'] if mill else 0

        print(f"{batch_size:<12,} {orig_rounds:<15} {mill_rounds:<15}")

    # save resultstext
    output_file = './SHAFT/result/compare_benchmark_results.txt'
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    with open(output_file, 'w') as f:
        # text
        f.write("=" * 100 + "\n")
        f.write("Compare functioncomparisontextresult\n")
        f.write("=" * 100 + "\n\n")

        # textresulttext
        f.write("| {:^12} | {:^20} | {:^15} | {:^15} | {:^12} |\n".format(
            "Batch Size", "Method", "Time (ms)", "Comm (MB)", "Rounds"))
        f.write("|" + "-" * 14 + "|" + "-" * 22 + "|" + "-" * 17 + "|" + "-" * 17 + "|" + "-" * 14 + "|\n")

        for r in results:
            method_name = r['method'] + ("+CUDA" if r['use_cuda'] else "")
            f.write("| {:>12,} | {:^20} | {:>15.2f} | {:>15.4f} | {:>12} |\n".format(
                r['batch_size'], method_name, r['total_time_ms'], r['total_bytes_MB'], r['comm_rounds']))

        f.write("\n")

        # comparisontext
        f.write("=" * 100 + "\n")
        f.write("comparisonanalysis (Original vs Millionaire)\n")
        f.write("=" * 100 + "\n\n")

        f.write("| {:^12} | {:^12} | {:^12} | {:^12} | {:^12} | {:^12} | {:^12} |\n".format(
            "Batch Size", "Orig Time", "Mill Time", "Speedup", "Orig MB", "Mill MB", "Comm Save"))
        f.write("|" + "-" * 14 + "|" + "-" * 14 + "|" + "-" * 14 + "|" + "-" * 14 + "|" + "-" * 14 + "|" + "-" * 14 + "|" + "-" * 14 + "|\n")

        for batch_size in batch_sizes:
            batch_results = {(r['method'], r['use_cuda']): r for r in results if r['batch_size'] == batch_size}
            orig = batch_results.get(('original', True))
            mill = batch_results.get(('millionaire', True))

            if orig and mill:
                speedup = orig['total_time_ms'] / mill['total_time_ms'] if mill['total_time_ms'] > 0 else 0
                comm_save = (1 - mill['total_bytes_MB'] / orig['total_bytes_MB']) * 100 if orig['total_bytes_MB'] > 0 else 0

                f.write("| {:>12,} | {:>12.2f} | {:>12.2f} | {:>11.2f}x | {:>12.4f} | {:>12.4f} | {:>11.1f}% |\n".format(
                    batch_size, orig['total_time_ms'], mill['total_time_ms'], speedup,
                    orig['total_bytes_MB'], mill['total_bytes_MB'], comm_save))

    print(f"\nresulttextsavetext: {output_file}")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
