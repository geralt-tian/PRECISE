#!/usr/bin/env python3

"""
GELU textcomparisontext

comparison RK8, Fourier, BOLT text GELU text
testtext: 2^10, 2^11, ..., 2^20
text: communicationtext,communicationtext,total time,precision
"""

import os
import sys
import time
import torch
import multiprocessing as mp
from multiprocessing import Process


def run_gelu_test(rank, world_size, result_queue, batch_size, method, use_cuda=False):
    """runtext GELU test"""
    # text CrypTen text
    import sys
    sys.path.insert(0, './SHAFT')

    # text __torch_function__ text
    import warnings
    warnings.filterwarnings('ignore', message='.*__torch_function__.*')

    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["RANK"] = str(rank)
    os.environ["RENDEZVOUS"] = f"file:///tmp/crypten_gelu_{batch_size}_{method}_{use_cuda}"
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = str(34000 + batch_size % 1000)

    import crypten
    import crypten.communicator as comm
    from crypten.config import cfg

    crypten.init()

    # text GELU text
    if method == 'rk8':
        cfg.functions.gelu_method = "rk8"
        cfg.functions.gelu_rk8_tau = 2.8
        # text:text use_cuda text Millionaire protocoltext CUDA
        cfg.functions.use_cuda = use_cuda
    elif method == 'fourier':
        cfg.functions.gelu_method = "fourier"
        cfg.functions.gelu_fs_terms = 8
        cfg.functions.gelu_fs_period = 8
    elif method == 'bolt':
        cfg.functions.gelu_method = "bolt"

    if rank == 0:
        mode = f"{method}" + ("+CUDA" if use_cuda else "")
        print(f"  test {mode}, batch_size={batch_size:,}...")

    # synchronize
    comm.get().barrier()

    # textdata
    device = 'cuda' if use_cuda and torch.cuda.is_available() else 'cpu'
    torch.manual_seed(42 + batch_size)  # textrandomtext
    x_plain = torch.rand(batch_size, dtype=torch.float, device=device) * 10 - 5  # [-5, 5]
    y_true = torch.nn.functional.gelu(x_plain, approximate="none")

    # warmup
    x_small = crypten.cryptensor(x_plain[:min(100, batch_size)], src=0)
    _ = x_small.gelu(approximate="none")

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    comm.get().barrier()

    # resettext
    comm.get().reset_communication_stats()

    # texttest - textdata(text)
    x_enc = crypten.cryptensor(x_plain, src=0)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    comm.get().barrier()

    # resettext(text GELU text)
    comm.get().reset_communication_stats()

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start = time.perf_counter()

    y_enc = x_enc.gelu(approximate="none")

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    total_time = (time.perf_counter() - start) * 1000

    # text(text get_plain_text text)
    comm_stats = comm.get().get_communication_stats()

    # textresult
    y_pred = y_enc.get_plain_text()

    # computetext(text rank 0)
    if rank == 0:
        err = (y_pred - y_true).abs()
        # textcompute [-2.7, 2.7] text
        err_mask = (x_plain >= -2.7) & (x_plain <= 2.7)
        err_in_range = err[err_mask]

        result_queue.put({
            'method': method,
            'use_cuda': use_cuda,
            'batch_size': batch_size,
            'total_time_ms': total_time,
            'total_bytes_MB': comm_stats['bytes'] / (1024 * 1024),
            'comm_rounds': comm_stats['rounds'],
            'mean_err': err_in_range.mean().item() if err_in_range.numel() > 0 else 0,
            'max_err': err_in_range.max().item() if err_in_range.numel() > 0 else 0,
        })


def run_single_test(batch_size, method, use_cuda=False):
    """runtexttest"""
    # cleanup
    path = f"/tmp/crypten_gelu_{batch_size}_{method}_{use_cuda}"
    if os.path.exists(path):
        os.remove(path)

    result_queue = mp.Queue()
    processes = []

    for rank in range(2):
        p = Process(target=run_gelu_test,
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
    print("=" * 100)
    print("GELU textcomparisontext: RK8 vs Fourier vs BOLT")
    print("=" * 100)
    print()

    # testtext
    batch_sizes = [2**10, 2**11, 2**12, 2**13, 2**14, 2**15, 2**16, 2**17, 2**18, 2**19, 2**20]

    # testtext - texttest CUDA text
    methods = [
        ('rk8', True),
        ('fourier', True),
        ('bolt', True),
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
    print("\n" + "=" * 120)
    print("resulttext")
    print("=" * 120)

    print(f"\n{'text':<12} {'text':<15} {'text(ms)':<12} {'communicationtext':<15} {'communicationtext':<10} {'text':<15} {'text':<15}")
    print("-" * 120)

    # text
    for batch_size in batch_sizes:
        batch_results = [r for r in results if r['batch_size'] == batch_size]
        for r in batch_results:
            method_name = r['method']
            if r['use_cuda']:
                method_name += "+CUDA"

            print(f"{batch_size:<12,} {method_name:<15} {r['total_time_ms']:<12.2f} "
                  f"{format_mb(r['total_bytes_MB']):<15} {r['comm_rounds']:<10} "
                  f"{r['mean_err']:<15.6f} {r['max_err']:<15.6f}")
        print()

    # RK8 vs Fourier comparison
    print("\n" + "=" * 100)
    print("RK8 vs Fourier comparison")
    print("=" * 100)

    print(f"\n{'text':<12} {'RK8 text':<12} {'Fourier text':<14} {'speedup':<10} {'RK8 communication':<12} {'Fourier communication':<14} {'communicationtext':<10}")
    print("-" * 100)

    for batch_size in batch_sizes:
        batch_results = {r['method']: r for r in results if r['batch_size'] == batch_size}

        rk8 = batch_results.get('rk8')
        fourier = batch_results.get('fourier')

        if rk8 and fourier:
            rk8_time = rk8['total_time_ms']
            fourier_time = fourier['total_time_ms']
            speedup = fourier_time / rk8_time if rk8_time > 0 else 0

            rk8_mb = rk8['total_bytes_MB']
            fourier_mb = fourier['total_bytes_MB']
            comm_save = (1 - rk8_mb / fourier_mb) * 100 if fourier_mb > 0 else 0

            print(f"{batch_size:<12,} {rk8_time:<12.2f} {fourier_time:<14.2f} {speedup:<10.2f}x "
                  f"{rk8_mb:<12.4f} {fourier_mb:<14.4f} {comm_save:<10.1f}%")

    # RK8 vs BOLT comparison
    print("\n" + "=" * 100)
    print("RK8 vs BOLT comparison")
    print("=" * 100)

    print(f"\n{'text':<12} {'RK8 text':<12} {'BOLT text':<12} {'speedup':<10} {'RK8 communication':<12} {'BOLT communication':<14} {'communicationtext':<10}")
    print("-" * 100)

    for batch_size in batch_sizes:
        batch_results = {r['method']: r for r in results if r['batch_size'] == batch_size}

        rk8 = batch_results.get('rk8')
        bolt = batch_results.get('bolt')

        if rk8 and bolt:
            rk8_time = rk8['total_time_ms']
            bolt_time = bolt['total_time_ms']
            speedup = bolt_time / rk8_time if rk8_time > 0 else 0

            rk8_mb = rk8['total_bytes_MB']
            bolt_mb = bolt['total_bytes_MB']
            comm_save = (1 - rk8_mb / bolt_mb) * 100 if bolt_mb > 0 else 0

            print(f"{batch_size:<12,} {rk8_time:<12.2f} {bolt_time:<12.2f} {speedup:<10.2f}x "
                  f"{rk8_mb:<12.4f} {bolt_mb:<14.4f} {comm_save:<10.1f}%")

    # communicationtextcomparison
    print("\n" + "=" * 100)
    print("communicationtextcomparison")
    print("=" * 100)

    print(f"\n{'text':<12} {'RK8':<15} {'Fourier':<15} {'BOLT':<15}")
    print("-" * 60)

    for batch_size in batch_sizes:
        batch_results = {r['method']: r for r in results if r['batch_size'] == batch_size}

        rk8 = batch_results.get('rk8')
        fourier = batch_results.get('fourier')
        bolt = batch_results.get('bolt')

        rk8_rounds = rk8['comm_rounds'] if rk8 else 0
        fourier_rounds = fourier['comm_rounds'] if fourier else 0
        bolt_rounds = bolt['comm_rounds'] if bolt else 0

        print(f"{batch_size:<12,} {rk8_rounds:<15} {fourier_rounds:<15} {bolt_rounds:<15}")

    # precisioncomparison
    print("\n" + "=" * 100)
    print("precisioncomparison (x ∈ [-2.7, 2.7] text)")
    print("=" * 100)

    print(f"\n{'text':<12} {'RK8 text':<15} {'Fourier text':<15} {'BOLT text':<15} {'RK8 text':<15} {'Fourier text':<15} {'BOLT text':<15}")
    print("-" * 120)

    for batch_size in batch_sizes:
        batch_results = {r['method']: r for r in results if r['batch_size'] == batch_size}

        rk8 = batch_results.get('rk8')
        fourier = batch_results.get('fourier')
        bolt = batch_results.get('bolt')

        print(f"{batch_size:<12,} "
              f"{rk8['mean_err'] if rk8 else 0:<15.6f} "
              f"{fourier['mean_err'] if fourier else 0:<15.6f} "
              f"{bolt['mean_err'] if bolt else 0:<15.6f} "
              f"{rk8['max_err'] if rk8 else 0:<15.6f} "
              f"{fourier['max_err'] if fourier else 0:<15.6f} "
              f"{bolt['max_err'] if bolt else 0:<15.6f}")

    # save results
    output_file = './SHAFT/result/gelu_benchmark_results.txt'
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    with open(output_file, 'w') as f:
        # text
        f.write("=" * 120 + "\n")
        f.write("GELU textcomparisontextresult: RK8 vs Fourier vs BOLT\n")
        f.write("=" * 120 + "\n\n")

        # textresulttext
        f.write("| {:^12} | {:^10} | {:^12} | {:^12} | {:^8} | {:^12} | {:^12} |\n".format(
            "Batch Size", "Method", "Time (ms)", "Comm (MB)", "Rounds", "Mean Err", "Max Err"))
        f.write("|" + "-" * 14 + "|" + "-" * 12 + "|" + "-" * 14 + "|" + "-" * 14 + "|" + "-" * 10 + "|" + "-" * 14 + "|" + "-" * 14 + "|\n")

        for r in results:
            method_name = r['method'] + ("+CUDA" if r['use_cuda'] else "")
            f.write("| {:>12,} | {:^10} | {:>12.2f} | {:>12.4f} | {:>8} | {:>12.6f} | {:>12.6f} |\n".format(
                r['batch_size'], method_name, r['total_time_ms'], r['total_bytes_MB'],
                r['comm_rounds'], r['mean_err'], r['max_err']))

        f.write("\n")

        # RK8 vs Fourier comparisontext
        f.write("=" * 120 + "\n")
        f.write("RK8 vs Fourier comparison\n")
        f.write("=" * 120 + "\n\n")

        f.write("| {:^12} | {:^12} | {:^12} | {:^10} | {:^12} | {:^12} | {:^10} |\n".format(
            "Batch Size", "RK8 Time", "Fourier Time", "Speedup", "RK8 MB", "Fourier MB", "Comm Save"))
        f.write("|" + "-" * 14 + "|" + "-" * 14 + "|" + "-" * 14 + "|" + "-" * 12 + "|" + "-" * 14 + "|" + "-" * 14 + "|" + "-" * 12 + "|\n")

        for batch_size in batch_sizes:
            batch_results = {r['method']: r for r in results if r['batch_size'] == batch_size}
            rk8 = batch_results.get('rk8')
            fourier = batch_results.get('fourier')

            if rk8 and fourier:
                speedup = fourier['total_time_ms'] / rk8['total_time_ms'] if rk8['total_time_ms'] > 0 else 0
                comm_save = (1 - rk8['total_bytes_MB'] / fourier['total_bytes_MB']) * 100 if fourier['total_bytes_MB'] > 0 else 0

                f.write("| {:>12,} | {:>12.2f} | {:>12.2f} | {:>9.2f}x | {:>12.4f} | {:>12.4f} | {:>9.1f}% |\n".format(
                    batch_size, rk8['total_time_ms'], fourier['total_time_ms'], speedup,
                    rk8['total_bytes_MB'], fourier['total_bytes_MB'], comm_save))

        f.write("\n")

        # RK8 vs BOLT comparisontext
        f.write("=" * 120 + "\n")
        f.write("RK8 vs BOLT comparison\n")
        f.write("=" * 120 + "\n\n")

        f.write("| {:^12} | {:^12} | {:^12} | {:^10} | {:^12} | {:^12} | {:^10} |\n".format(
            "Batch Size", "RK8 Time", "BOLT Time", "Speedup", "RK8 MB", "BOLT MB", "Comm Save"))
        f.write("|" + "-" * 14 + "|" + "-" * 14 + "|" + "-" * 14 + "|" + "-" * 12 + "|" + "-" * 14 + "|" + "-" * 14 + "|" + "-" * 12 + "|\n")

        for batch_size in batch_sizes:
            batch_results = {r['method']: r for r in results if r['batch_size'] == batch_size}
            rk8 = batch_results.get('rk8')
            bolt = batch_results.get('bolt')

            if rk8 and bolt:
                speedup = bolt['total_time_ms'] / rk8['total_time_ms'] if rk8['total_time_ms'] > 0 else 0
                comm_save = (1 - rk8['total_bytes_MB'] / bolt['total_bytes_MB']) * 100 if bolt['total_bytes_MB'] > 0 else 0

                f.write("| {:>12,} | {:>12.2f} | {:>12.2f} | {:>9.2f}x | {:>12.4f} | {:>12.4f} | {:>9.1f}% |\n".format(
                    batch_size, rk8['total_time_ms'], bolt['total_time_ms'], speedup,
                    rk8['total_bytes_MB'], bolt['total_bytes_MB'], comm_save))

    print(f"\nresulttextsavetext: {output_file}")


if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    main()
