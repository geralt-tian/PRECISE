#!/usr/bin/env python3
"""
Test MPC implementation of LUT + NR rsqrt.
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
    """Test rsqrt LUT + NR in MPC."""
    rank = comm.get().get_rank()

    from crypten.mpc.primitives.rsqrt_lut_nr import rsqrt_lut_nr, rsqrt_lut_nr_plaintext

    if rank == 0:
        print("=" * 60)
        print("Testing rsqrt LUT + NR (MPC)")
        print("=" * 60)

    SCALE = 65536  # 2^16

    # Test cases
    test_x = [1.0, 4.0, 16.0, 50.0, 64.0, 100.0, 128.0]

    if rank == 0:
        print(f"\n{'x':>8} | {'expected':>12} | {'MPC result':>12} | {'error':>10}")
        print("-" * 55)

    for x_real in test_x:
        # Create encrypted input (Q48.16 fixed-point)
        x_int = int(x_real * SCALE)
        x_enc = crypten.cryptensor(
            torch.tensor([x_int], dtype=torch.long),
            precision=0  # Already scaled, no encoder scaling
        )

        # Compute rsqrt
        try:
            result_enc = rsqrt_lut_nr(x_enc._tensor, nr_iters=2)
            result_int = result_enc.reveal().item()
            result_real = result_int / SCALE
        except Exception as e:
            if rank == 0:
                print(f"{x_real:>8.1f} | Error: {e}")
            continue

        # Expected result
        expected = 1.0 / (x_real ** 0.5)
        error = abs(result_real - expected) / expected * 100

        if rank == 0:
            print(f"{x_real:>8.1f} | {expected:>12.6f} | {result_real:>12.6f} | {error:>9.4f}%")

    if rank == 0:
        print("\n" + "=" * 60)


if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, run_test)
    launcher.start()
    launcher.join()
