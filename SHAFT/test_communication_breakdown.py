#!/usr/bin/env python3
"""analysis Millionaire ReLU communication timedistribution"""

import os
import sys
import time
import torch
import multiprocessing as mp

def run_party(rank, world_size, batch_size, result_queue):
    """runtext party texttest"""
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29501"
    os.environ["RENDEZVOUS"] = "env://"

    import crypten
    crypten.init()

    from crypten.mpc.primitives.millionaire.dealer_ot_packed import DealerOTProtocolPacked
    from crypten.mpc.primitives.millionaire.ot_interface import register_ot_protocol
    from crypten.mpc.primitives.millionaire import millionaire_relu_direct
    import crypten.communicator as comm

    # resettextgeneratetext
    DealerOTProtocolPacked._shared_generator = None
    DealerOTProtocolPacked._generator_seed = None

    ot_protocol = DealerOTProtocolPacked(dynamic=True, bitwidth=64, radix_base=4)
    register_ot_protocol(ot_protocol)

    # createtestdata
    if rank == 0:
        x_share = torch.randn(batch_size) * 100
    else:
        x_share = torch.zeros(batch_size)

    from crypten.mpc.primitives import ArithmeticSharedTensor
    x = ArithmeticSharedTensor.from_shares(x_share.long(), precision=0)

    comm.get().barrier()

    # warmup
    _ = millionaire_relu_direct(x, bitwidth=64, radix_base=4)
    ot_protocol.reset_indices()

    comm.get().barrier()

    # text
    start = time.time()
    result = millionaire_relu_direct(x, bitwidth=64, radix_base=4)
    elapsed = time.time() - start

    offline_time = ot_protocol.offline_time
    online_time = elapsed - offline_time

    comm.get().barrier()
    result_plain = result.get_plain_text()

    if rank == 0:
        result_queue.put({
            'total': elapsed * 1000,
            'offline': offline_time * 1000,
            'online': online_time * 1000
        })

    comm.get().barrier()

def main():
    print("=" * 60)
    print("Millionaire ReLU communication timeanalysis")
    print("=" * 60)

    for batch_size in [100, 1000, 10000]:
        result_queue = mp.Queue()

        p0 = mp.Process(target=run_party, args=(0, 2, batch_size, result_queue))
        p1 = mp.Process(target=run_party, args=(1, 2, batch_size, result_queue))

        p0.start()
        p1.start()
        p0.join()
        p1.join()

        result = result_queue.get()

        print(f"\nbatch_size = {batch_size}")
        print(f"  total time:   {result['total']:.3f} ms")
        print(f"  offline:     {result['offline']:.3f} ms ({result['offline']/result['total']*100:.1f}%)")
        print(f"  online:     {result['online']:.3f} ms ({result['online']/result['total']*100:.1f}%)")

        # estimatecommunication overhead
        # OT: 2 text, ANDtext: 4 text (log2(16)), text 6 text
        rounds = 6
        latency_per_round = result['online'] / rounds
        print(f"  estimateper-round latency: {latency_per_round:.3f} ms (assuming {rounds} text)")

if __name__ == "__main__":
    main()
