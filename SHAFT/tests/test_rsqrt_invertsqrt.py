#!/usr/bin/env python3
"""
Test rsqrt_invertsqrt in real 2PC mode.
"""
import pathlib

import logging
import multiprocessing
import os
import uuid
import torch
import sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import crypten
import crypten.communicator as comm
from crypten.mpc.primitives import ArithmeticSharedTensor
from crypten.mpc.primitives.rsqrt_invertsqrt import (
    rsqrt_invertsqrt,
    rsqrt_invertsqrt_plaintext,
)


class MultiProcessLauncher:
    def __init__(self, world_size, run_process_fn, fn_args=None):
        env = os.environ.copy()
        env["WORLD_SIZE"] = str(world_size)
        multiprocessing.set_start_method("spawn", force=True)

        INIT_METHOD = "file:///tmp/crypten-rendezvous-{}".format(uuid.uuid1())
        env["RENDEZVOUS"] = INIT_METHOD

        self.processes = []
        for rank in range(world_size):
            process = multiprocessing.Process(
                target=self.__class__._run_process,
                name=f"process {rank}",
                args=(rank, world_size, env, run_process_fn, fn_args),
            )
            self.processes.append(process)

        if crypten.mpc.ttp_required():
            ttp_process = multiprocessing.Process(
                target=self.__class__._run_process,
                name="TTP",
                args=(world_size, world_size, env, crypten.mpc.provider.TTPServer, None),
            )
            self.processes.append(ttp_process)

    @classmethod
    def _run_process(cls, rank, world_size, env, run_process_fn, fn_args):
        for env_key, env_value in env.items():
            os.environ[env_key] = env_value
        os.environ["RANK"] = str(rank)
        logging.getLogger().setLevel(logging.WARNING)
        crypten.init()
        if fn_args is None:
            run_process_fn()
        else:
            run_process_fn(fn_args)

    def start(self):
        for process in self.processes:
            process.start()

    def join(self):
        for process in self.processes:
            process.join()


def run_test():
    """Run rsqrt_invertsqrt test."""
    rank = comm.get().get_rank()

    if rank == 0:
        print("=" * 70)
        print("rsqrt_invertsqrt Test (A2B + prefix-OR based)")
        print("=" * 70)

    # Test values covering the input range
    test_values = [0.01, 0.1, 0.5, 1.0, 2.0, 4.0, 10.0, 50.0, 100.0, 128.0]

    if rank == 0:
        print(f"\n| x_real | Expected | Computed | Rel Error |")
        print(f"|--------|----------|----------|-----------|")

    for x_real in test_values:
        torch.manual_seed(42)

        # Convert to fixed-point
        x_int = torch.tensor([round(x_real * 65536)], dtype=torch.long)

        # Create proper secret shares
        x_enc = crypten.cryptensor(x_int, precision=0)

        # Reset communication counter
        comm.get().reset_communication_stats()

        # Run rsqrt_invertsqrt
        y_enc = rsqrt_invertsqrt(x_enc._tensor)

        bytes_sent = comm.get().comm_bytes
        rounds = comm.get().comm_rounds

        # Get result
        y_int = y_enc.reveal().item()
        y_computed = y_int / 65536.0

        # Expected value
        y_expected = 1.0 / np.sqrt(x_real)

        # Plaintext reference
        y_plaintext = rsqrt_invertsqrt_plaintext(x_real)

        # Relative error
        rel_err = abs(y_computed - y_expected) / y_expected * 100

        if rank == 0:
            print(f"| {x_real:<6.2f} | {y_expected:<8.4f} | {y_computed:<8.4f} | {rel_err:<8.2f}% |")

    # Communication measurement
    if rank == 0:
        print(f"\n--- Communication Stats (last operation) ---")
        print(f"Bytes sent: {bytes_sent}")
        print(f"Rounds: {rounds}")

    # Batch test
    if rank == 0:
        print(f"\n--- Batch Test ---")

    for batch_size in [1, 10, 100]:
        torch.manual_seed(42)
        x_real_batch = torch.rand(batch_size) * 127 + 1  # x ∈ [1, 128]
        x_int = (x_real_batch * 65536).long()
        x_enc = crypten.cryptensor(x_int, precision=0)

        comm.get().reset_communication_stats()
        y_enc = rsqrt_invertsqrt(x_enc._tensor)

        bytes_sent = comm.get().comm_bytes
        rounds = comm.get().comm_rounds

        if rank == 0:
            bpe = bytes_sent / batch_size
            print(f"Batch {batch_size}: {bytes_sent} bytes ({bpe:.1f} bytes/elem), {rounds} rounds")

    if rank == 0:
        print("\n" + "=" * 70)


if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, run_test)
    launcher.start()
    launcher.join()
