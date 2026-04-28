#!/usr/bin/env python3
"""
ReLU CPU vs CUDA comparisontext

comparison:
1. text ReLU (CUDA) - text CUDA text
2. text ReLU (CPU) - text CPU
3. Millionaire ReLU (CUDA input) - CUDA input,text CPU text
4. Millionaire ReLU (CPU) - text CPU

textmetric:
- total time
- communicationtext (bytes)
- communicationtext
"""

import torch
import time
import sys
import os

sys.path.insert(0, './SHAFT')

import crypten
import crypten.communicator as comm
from crypten.config import cfg


class ReluBenchmark:
    """ReLU texttesttext"""

    def __init__(self, n_elements=10000, n_trials=5, warmup=2):
        self.n_elements = n_elements
        self.n_trials = n_trials
        self.warmup = warmup
        self.results = []

    def reset_comm_stats(self):
        """resetcommunicationtext"""
        communicator = comm.get()
        communicator.reset_communication_stats()

    def get_comm_stats(self):
        """textcommunicationtext"""
        communicator = comm.get()
        stats = communicator.get_communication_stats()
        return stats

    def benchmark_original_relu_cuda(self):
        """testtext ReLU (CUDA)"""
        if not torch.cuda.is_available():
            print("CUDA text,skip CUDA test")
            return None

        print("\n" + "=" * 60)
        print("test: text ReLU (CUDA)")
        print("=" * 60)

        cfg.functions.relu_method = "original"

        # create CUDA tensor
        x = torch.randn(self.n_elements, device='cuda')
        x_enc = crypten.cryptensor(x)

        print(f"inputtext: {x.device}")
        print(f"Share text: {x_enc._tensor.share.device}")

        # warmup
        for _ in range(self.warmup):
            _ = x_enc.relu()
            torch.cuda.synchronize()

        # test
        self.reset_comm_stats()
        times = []

        for trial in range(self.n_trials):
            torch.cuda.synchronize()
            start = time.perf_counter()

            y = x_enc.relu()

            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            times.append(elapsed)
            print(f"  Trial {trial+1}: {elapsed*1000:.3f} ms, outputtext: {y._tensor.share.device}")

        stats = self.get_comm_stats()

        result = {
            'name': 'Original ReLU (CUDA)',
            'device': 'cuda',
            'method': 'original',
            'mean_ms': sum(times) / len(times) * 1000,
            'min_ms': min(times) * 1000,
            'max_ms': max(times) * 1000,
            'total_bytes': stats.get('bytes', 0),
            'comm_rounds': stats.get('rounds', 0),
        }
        self.results.append(result)
        return result

    def benchmark_original_relu_cpu(self):
        """testtext ReLU (CPU)"""
        print("\n" + "=" * 60)
        print("test: text ReLU (CPU)")
        print("=" * 60)

        cfg.functions.relu_method = "original"

        # create CPU tensor
        x = torch.randn(self.n_elements, device='cpu')
        x_enc = crypten.cryptensor(x)

        print(f"inputtext: {x.device}")
        print(f"Share text: {x_enc._tensor.share.device}")

        # warmup
        for _ in range(self.warmup):
            _ = x_enc.relu()

        # test
        self.reset_comm_stats()
        times = []

        for trial in range(self.n_trials):
            start = time.perf_counter()

            y = x_enc.relu()

            elapsed = time.perf_counter() - start
            times.append(elapsed)
            print(f"  Trial {trial+1}: {elapsed*1000:.3f} ms, outputtext: {y._tensor.share.device}")

        stats = self.get_comm_stats()

        result = {
            'name': 'Original ReLU (CPU)',
            'device': 'cpu',
            'method': 'original',
            'mean_ms': sum(times) / len(times) * 1000,
            'min_ms': min(times) * 1000,
            'max_ms': max(times) * 1000,
            'total_bytes': stats.get('bytes', 0),
            'comm_rounds': stats.get('rounds', 0),
        }
        self.results.append(result)
        return result

    def benchmark_millionaire_relu_cuda(self):
        """test Millionaire ReLU (CUDA input)"""
        if not torch.cuda.is_available():
            print("CUDA text,skip CUDA test")
            return None

        print("\n" + "=" * 60)
        print("test: Millionaire ReLU (CUDA input)")
        print("=" * 60)

        try:
            from crypten.mpc.primitives.millionaire import setup_dealer_relu_dynamic, reset_millionaire_stats

            cfg.functions.relu_method = "millionaire"
            setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)

            # create CUDA tensor
            x = torch.randn(self.n_elements, device='cuda')
            x_enc = crypten.cryptensor(x)

            print(f"inputtext: {x.device}")
            print(f"Share text: {x_enc._tensor.share.device}")

            # warmup
            for _ in range(self.warmup):
                reset_millionaire_stats()
                _ = x_enc.relu()
                torch.cuda.synchronize()

            # test
            self.reset_comm_stats()
            reset_millionaire_stats()
            times = []

            for trial in range(self.n_trials):
                torch.cuda.synchronize()
                start = time.perf_counter()

                y = x_enc.relu()

                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                times.append(elapsed)
                print(f"  Trial {trial+1}: {elapsed*1000:.3f} ms, outputtext: {y._tensor.share.device}")

            stats = self.get_comm_stats()

            result = {
                'name': 'Millionaire ReLU (CUDA)',
                'device': 'cuda',
                'method': 'millionaire',
                'mean_ms': sum(times) / len(times) * 1000,
                'min_ms': min(times) * 1000,
                'max_ms': max(times) * 1000,
                'total_bytes': stats.get('bytes', 0),
                'comm_rounds': stats.get('rounds', 0),
            }
            self.results.append(result)
            return result

        except Exception as e:
            print(f"Millionaire ReLU (CUDA) testfailed: {e}")
            import traceback
            traceback.print_exc()
            return None

    def benchmark_millionaire_relu_cpu(self):
        """test Millionaire ReLU (CPU)"""
        print("\n" + "=" * 60)
        print("test: Millionaire ReLU (CPU)")
        print("=" * 60)

        try:
            from crypten.mpc.primitives.millionaire import setup_dealer_relu_dynamic, reset_millionaire_stats

            cfg.functions.relu_method = "millionaire"
            setup_dealer_relu_dynamic(bitwidth=64, radix_base=4)

            # create CPU tensor
            x = torch.randn(self.n_elements, device='cpu')
            x_enc = crypten.cryptensor(x)

            print(f"inputtext: {x.device}")
            print(f"Share text: {x_enc._tensor.share.device}")

            # warmup
            for _ in range(self.warmup):
                reset_millionaire_stats()
                _ = x_enc.relu()

            # test
            self.reset_comm_stats()
            reset_millionaire_stats()
            times = []

            for trial in range(self.n_trials):
                start = time.perf_counter()

                y = x_enc.relu()

                elapsed = time.perf_counter() - start
                times.append(elapsed)
                print(f"  Trial {trial+1}: {elapsed*1000:.3f} ms, outputtext: {y._tensor.share.device}")

            stats = self.get_comm_stats()

            result = {
                'name': 'Millionaire ReLU (CPU)',
                'device': 'cpu',
                'method': 'millionaire',
                'mean_ms': sum(times) / len(times) * 1000,
                'min_ms': min(times) * 1000,
                'max_ms': max(times) * 1000,
                'total_bytes': stats.get('bytes', 0),
                'comm_rounds': stats.get('rounds', 0),
            }
            self.results.append(result)
            return result

        except Exception as e:
            print(f"Millionaire ReLU (CPU) testfailed: {e}")
            import traceback
            traceback.print_exc()
            return None

    def print_summary(self):
        """textresult"""
        print("\n" + "=" * 80)
        print("textcomparisontext")
        print("=" * 80)
        print(f"testtext: {self.n_elements} text, {self.n_trials} text")
        print()

        # text
        headers = ['text', 'text', 'text(ms)', 'text(ms)', 'text(ms)', 'communicationtext(KB)', 'communicationtext']
        widths = [25, 8, 14, 12, 12, 14, 10]

        header_line = ''.join(f'{h:<{w}}' for h, w in zip(headers, widths))
        print(header_line)
        print('-' * sum(widths))

        for r in self.results:
            bytes_kb = r['total_bytes'] / 1024 if r['total_bytes'] else 0
            row = [
                r['name'],
                r['device'],
                f"{r['mean_ms']:.3f}",
                f"{r['min_ms']:.3f}",
                f"{r['max_ms']:.3f}",
                f"{bytes_kb:.2f}",
                str(r['comm_rounds']),
            ]
            row_line = ''.join(f'{v:<{w}}' for v, w in zip(row, widths))
            print(row_line)

        # computespeedup
        print("\n" + "-" * 80)
        print("analysis:")

        original_cpu = next((r for r in self.results if r['name'] == 'Original ReLU (CPU)'), None)
        original_cuda = next((r for r in self.results if r['name'] == 'Original ReLU (CUDA)'), None)
        mill_cpu = next((r for r in self.results if r['name'] == 'Millionaire ReLU (CPU)'), None)
        mill_cuda = next((r for r in self.results if r['name'] == 'Millionaire ReLU (CUDA)'), None)

        if original_cpu and original_cuda:
            speedup = original_cpu['mean_ms'] / original_cuda['mean_ms']
            print(f"  text ReLU CUDA speedup: {speedup:.2f}x (text CPU)")

        if mill_cpu and mill_cuda:
            speedup = mill_cpu['mean_ms'] / mill_cuda['mean_ms']
            print(f"  Millionaire ReLU CUDA speedup: {speedup:.2f}x (text CPU)")

        if original_cpu and mill_cpu:
            ratio = mill_cpu['mean_ms'] / original_cpu['mean_ms']
            print(f"  Millionaire vs text (CPU): {ratio:.2f}x text")

        if original_cuda and mill_cuda:
            ratio = mill_cuda['mean_ms'] / original_cuda['mean_ms']
            print(f"  Millionaire vs text (CUDA): {ratio:.2f}x text")

        if original_cpu and mill_cpu:
            orig_bytes = original_cpu['total_bytes'] / 1024
            mill_bytes = mill_cpu['total_bytes'] / 1024
            print(f"\n  communicationtextcomparison (CPU):")
            print(f"    text ReLU: {orig_bytes:.2f} KB")
            print(f"    Millionaire: {mill_bytes:.2f} KB")
            if orig_bytes > 0:
                ratio = mill_bytes / orig_bytes
                print(f"    text: {ratio:.2f}x")


def run_single_party_test():
    """single-partytest(text)"""
    print("=" * 80)
    print("single-partytexttest (textverifytextcorrecttext)")
    print("=" * 80)

    crypten.init()

    benchmark = ReluBenchmark(n_elements=1000, n_trials=3, warmup=1)

    # testtextconfiguration
    benchmark.benchmark_original_relu_cpu()

    if torch.cuda.is_available():
        benchmark.benchmark_original_relu_cuda()

    benchmark.benchmark_millionaire_relu_cpu()

    if torch.cuda.is_available():
        benchmark.benchmark_millionaire_relu_cuda()

    benchmark.print_summary()


def run_multiparty_test():
    """texttest"""
    import crypten.mpc as mpc

    @mpc.run_multiprocess(world_size=2)
    def _run_benchmark():
        print("=" * 80)
        print(f"texttest - Party {comm.get().get_rank()}")
        print("=" * 80)

        benchmark = ReluBenchmark(n_elements=10000, n_trials=5, warmup=2)

        # testtextconfiguration
        benchmark.benchmark_original_relu_cpu()

        if torch.cuda.is_available():
            benchmark.benchmark_original_relu_cuda()

        benchmark.benchmark_millionaire_relu_cpu()

        if torch.cuda.is_available():
            benchmark.benchmark_millionaire_relu_cuda()

        # text rank 0 text
        if comm.get().get_rank() == 0:
            benchmark.print_summary()

    _run_benchmark()


def main():
    import argparse
    parser = argparse.ArgumentParser(description='ReLU CPU vs CUDA comparisontext')
    parser.add_argument('--mode', choices=['single', 'multi'], default='single',
                        help='runtext: single (single-partytext) text multi (texttest)')
    parser.add_argument('--n-elements', type=int, default=10000,
                        help='testtext')
    parser.add_argument('--n-trials', type=int, default=5,
                        help='testtext')

    args = parser.parse_args()

    print("ReLU CPU vs CUDA comparisontext")
    print(f"CUDA text: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA text: {torch.cuda.get_device_name(0)}")
    print()

    if args.mode == 'single':
        run_single_party_test()
    else:
        run_multiparty_test()


if __name__ == "__main__":
    main()
