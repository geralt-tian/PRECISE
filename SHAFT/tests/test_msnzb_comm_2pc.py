#!/usr/bin/env python3
"""
Test MSNZB communication in real 2PC mode.
"""
import pathlib

import logging
import multiprocessing
import os
import uuid
import torch
import sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import crypten
import crypten.communicator as comm
from crypten.mpc.primitives import ArithmeticSharedTensor
from crypten.mpc.primitives.msnzb_comparison import msnzb_comparison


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
    """Run MSNZB test."""
    rank = comm.get().get_rank()

    bucket_counts = [8, 16, 24, 32, 48]

    if rank == 0:
        print("=" * 70)
        print("MSNZB Communication Measurement (2PC)")
        print("=" * 70)
        print(f"\n| Buckets | Bytes | Rounds | Bytes/Bucket |")
        print(f"|---------|-------|--------|--------------|")

    for num_buckets in bucket_counts:
        torch.manual_seed(42)
        x_int = torch.tensor([3276800], dtype=torch.long)  # x_real = 50

        # Create proper secret shares
        x_enc = crypten.cryptensor(x_int, precision=0)

        comm.get().reset_communication_stats()

        # Run MSNZB on the internal tensor
        z = msnzb_comparison(x_enc._tensor, num_buckets=num_buckets)

        bytes_sent = comm.get().comm_bytes
        rounds = comm.get().comm_rounds

        if rank == 0:
            bpb = bytes_sent / num_buckets
            print(f"| {num_buckets:<7} | {bytes_sent:<5} | {rounds:<6} | {bpb:<12.1f} |")

    # Batch scaling
    if rank == 0:
        print(f"\n--- Batch Scaling (24 buckets) ---")
        print(f"| Batch | Bytes | Rounds | Bytes/Elem |")
        print(f"|-------|-------|--------|------------|")

    for batch_size in [1, 10, 100]:
        torch.manual_seed(42)
        x_int = torch.randint(65536, 6553600, (batch_size,), dtype=torch.long)
        x_enc = crypten.cryptensor(x_int, precision=0)

        comm.get().reset_communication_stats()
        z = msnzb_comparison(x_enc._tensor, num_buckets=24)

        bytes_sent = comm.get().comm_bytes
        rounds = comm.get().comm_rounds

        if rank == 0:
            bpe = bytes_sent / batch_size
            print(f"| {batch_size:<5} | {bytes_sent:<5} | {rounds:<6} | {bpe:<10.1f} |")

    if rank == 0:
        print("\n" + "=" * 70)


if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, run_test)
    launcher.start()
    launcher.join()
