#!/usr/bin/env python3
"""
Debug MPC operations for polynomial evaluation.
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
    """Debug MPC operations."""
    rank = comm.get().get_rank()

    from crypten.mpc.primitives.arithmetic import ArithmeticSharedTensor

    if rank == 0:
        print("=" * 60)
        print("MPC Operations Debug")
        print("=" * 60)

    SCALE = 65536

    # Test 1: Basic multiplication by integer
    if rank == 0:
        print("\n--- Test 1: Multiplication by integer ---")

    x_int = 102400  # 1.5625 in Q48.16
    c = 3294  # First polynomial coefficient

    x_enc = crypten.cryptensor(torch.tensor([x_int], dtype=torch.long), precision=0)

    # Method 1: Direct multiplication
    result1 = x_enc._tensor * c
    r1_val = result1.reveal().item()

    # Method 2: Using share directly
    result2_share = x_enc._tensor.share * c
    result2 = ArithmeticSharedTensor.from_shares(result2_share, precision=0)
    r2_val = result2.reveal().item()

    expected = x_int * c

    if rank == 0:
        print(f"  x_int = {x_int}, c = {c}")
        print(f"  Expected: {expected}")
        print(f"  Method 1 (x * c): {r1_val}")
        print(f"  Method 2 (share * c): {r2_val}")

    # Test 2: Division (truncation)
    if rank == 0:
        print("\n--- Test 2: Division (truncation) ---")

    val = x_int * c  # Should be 337305600
    val_enc = crypten.cryptensor(torch.tensor([val], dtype=torch.long), precision=0)

    result_div = val_enc._tensor.div(SCALE)
    rd_val = result_div.reveal().item()

    expected_div = val // SCALE

    if rank == 0:
        print(f"  val = {val}")
        print(f"  Expected div: {expected_div}")
        print(f"  MPC div: {rd_val}")

    # Test 3: Addition with integer
    if rank == 0:
        print("\n--- Test 3: Addition with integer ---")

    a_int = 5146
    b_int = -25250

    a_enc = crypten.cryptensor(torch.tensor([a_int], dtype=torch.long), precision=0)

    # Method 1: Using + operator
    result_add1 = a_enc._tensor + b_int
    ra1_val = result_add1.reveal().item()

    # Method 2: Using share
    result_add2_share = a_enc._tensor.share + b_int
    result_add2 = ArithmeticSharedTensor.from_shares(result_add2_share, precision=0)
    ra2_val = result_add2.reveal().item()

    expected_add = a_int + b_int

    if rank == 0:
        print(f"  a = {a_int}, b = {b_int}")
        print(f"  Expected: {expected_add}")
        print(f"  Method 1 (+): {ra1_val}")
        print(f"  Method 2 (share+): {ra2_val}")

    # Test 4: Complete Horner step
    if rank == 0:
        print("\n--- Test 4: Horner's method step ---")

    u_int = 102400  # 1.5625 in Q48.16
    c0 = 3294
    c1 = -25250

    u_enc = crypten.cryptensor(torch.tensor([u_int], dtype=torch.long), precision=0)

    # p = u * c0 / SCALE + c1
    p1 = u_enc._tensor * c0
    p1_val = p1.reveal().item()

    p2 = p1.div(SCALE)
    p2_val = p2.reveal().item()

    p3 = p2 + c1
    p3_val = p3.reveal().item()

    expected_p1 = u_int * c0
    expected_p2 = expected_p1 // SCALE
    expected_p3 = expected_p2 + c1

    if rank == 0:
        print(f"  u = {u_int}, c0 = {c0}, c1 = {c1}")
        print(f"  Step 1 (u*c0): expected={expected_p1}, got={p1_val}")
        print(f"  Step 2 (div): expected={expected_p2}, got={p2_val}")
        print(f"  Step 3 (+c1): expected={expected_p3}, got={p3_val}")

    # Test 5: Full polynomial evaluation (degree 4)
    if rank == 0:
        print("\n--- Test 5: Full polynomial evaluation ---")

    coeffs = [3294, -25250, 78038, -125954, 135398]
    u_int = 102400

    u_enc = crypten.cryptensor(torch.tensor([u_int], dtype=torch.long), precision=0)

    # Horner's method
    p = u_enc._tensor * coeffs[0]
    p = p.div(SCALE)
    p = p + coeffs[1]

    for c in coeffs[2:]:
        p = p * u_enc._tensor
        p = p.div(SCALE)
        p = p + c

    p_val = p.reveal().item()

    # Expected (plaintext)
    expected = u_int * coeffs[0] // SCALE + coeffs[1]
    for c in coeffs[2:]:
        expected = expected * u_int // SCALE + c

    if rank == 0:
        print(f"  u = {u_int}, coeffs = {coeffs}")
        print(f"  Expected: {expected}, real = {expected / SCALE:.6f}")
        print(f"  MPC result: {p_val}, real = {p_val / SCALE:.6f}")
        print(f"  Target (rsqrt(1.5625)): {1/1.5625**0.5:.6f}")

    if rank == 0:
        print("\n" + "=" * 60)


if __name__ == "__main__":
    launcher = MultiProcessLauncher(2, run_test)
    launcher.start()
    launcher.join()
