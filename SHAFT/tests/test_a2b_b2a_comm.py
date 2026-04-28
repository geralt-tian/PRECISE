#!/usr/bin/env python3
"""
Test CrypTen native A2B and B2A communication.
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
    """Test A2B and B2A communication."""
    from crypten.mpc.primitives import ArithmeticSharedTensor
    from crypten.mpc.primitives.binary import BinarySharedTensor
    from crypten.mpc.primitives.converters import _A2B, _B2A
    from crypten.mpc.primitives import beaver

    rank = comm.get().get_rank()

    if rank == 0:
        print("=" * 70)
        print("CrypTen Native A2B/B2A Communication Test")
        print("=" * 70)

    # Test 1: A2B for single 64-bit value
    if rank == 0:
        print("\n--- A2B Tests ---")

    for n_values in [1, 10, 24, 64]:
        torch.manual_seed(42)
        x_int = torch.randint(1, 1000000, (n_values,), dtype=torch.long)
        x_enc = crypten.cryptensor(x_int, precision=0)

        comm.get().reset_communication_stats()
        x_binary = _A2B(x_enc._tensor)
        bytes_a2b = comm.get().comm_bytes
        rounds_a2b = comm.get().comm_rounds

        if rank == 0:
            print(f"A2B ({n_values} values): {bytes_a2b} bytes, {rounds_a2b} rounds, {bytes_a2b/n_values:.1f} bytes/val")

    # Test 2: B2A for different bit counts
    if rank == 0:
        print("\n--- B2A Tests ---")

    # B2A with bits=1 (single bit)
    torch.manual_seed(42)
    x_int = torch.tensor([1], dtype=torch.long)
    x_enc = crypten.cryptensor(x_int, precision=0)
    x_binary = _A2B(x_enc._tensor)

    comm.get().reset_communication_stats()
    x_arith = _B2A(x_binary, bits=1)
    bytes_b2a_1bit = comm.get().comm_bytes
    rounds_b2a_1bit = comm.get().comm_rounds
    if rank == 0:
        print(f"B2A (1 value, bits=1): {bytes_b2a_1bit} bytes, {rounds_b2a_1bit} rounds")

    # B2A with bits=64 (full)
    comm.get().reset_communication_stats()
    x_arith = _B2A(x_binary, bits=64)
    bytes_b2a_64bit = comm.get().comm_bytes
    rounds_b2a_64bit = comm.get().comm_rounds
    if rank == 0:
        print(f"B2A (1 value, bits=64): {bytes_b2a_64bit} bytes, {rounds_b2a_64bit} rounds")

    # B2A with bits=5 (enough for index 0-23)
    comm.get().reset_communication_stats()
    x_arith = _B2A(x_binary, bits=5)
    bytes_b2a_5bit = comm.get().comm_bytes
    rounds_b2a_5bit = comm.get().comm_rounds
    if rank == 0:
        print(f"B2A (1 value, bits=5): {bytes_b2a_5bit} bytes, {rounds_b2a_5bit} rounds")

    # Test 3: B2A_single_bit for multiple values
    if rank == 0:
        print("\n--- B2A_single_bit Tests ---")

    for n_bits in [1, 5, 24, 64]:
        torch.manual_seed(42)
        # Create n_bits binary values (each is a single bit stored in 64-bit)
        bits = torch.randint(0, 2, (n_bits,), dtype=torch.long)
        bits_binary = BinarySharedTensor.from_shares(bits)

        comm.get().reset_communication_stats()
        bits_arith = beaver.B2A_single_bit(bits_binary)
        bytes_b2a = comm.get().comm_bytes
        rounds_b2a = comm.get().comm_rounds

        if rank == 0:
            print(f"B2A_single_bit ({n_bits} bits): {bytes_b2a} bytes, {rounds_b2a} rounds, {bytes_b2a/n_bits:.1f} bytes/bit")

    if rank == 0:
        print("\n" + "=" * 70)


if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, run_test)
    launcher.start()
    launcher.join()
