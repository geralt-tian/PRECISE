"""
testtext torch.cat text CrypTen 2PC text
textverify c2w text
"""
import pathlib

import os
import sys
import torch
import torch.nn as nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import crypten as ct


# ============================================================================
# test1: text horizontal concat
# ============================================================================

class SimpleCat1D(nn.Module):
    def forward(self, x):
        # x: [1, 6]
        # text
        a = x[:, :3]  # [1, 3]
        b = x[:, 3:]  # [1, 3]
        return torch.cat([a, b], dim=-1)  # [1, 6]


# ============================================================================
# test2: 2D tensor concat
# ============================================================================

class SimpleCat2D(nn.Module):
    def forward(self, x):
        # x: [1, 12]
        # reshape to [1, 3, 4]
        x_2d = x.view(1, 3, 4)
        
        # text3text1text
        left = x_2d[:, :, :3]   # [1, 3, 3]
        right = x_2d[:, :, 3:4]  # [1, 3, 1]
        
        # text
        result = torch.cat([left, right], dim=-1)  # [1, 3, 4]
        
        return result.view(1, -1)  # [1, 12]


# ============================================================================
# test3: text
# ============================================================================

class VerticalCat(nn.Module):
    def forward(self, x):
        # x: [1, 16]
        # text [1, 12] text [1, 4]
        top = x[:, :12].view(3, 4)     # [3, 4]
        bottom = x[:, 12:].view(1, 4)  # [1, 4]
        
        # text
        result = torch.cat([top, bottom], dim=0)  # [4, 4]
        
        return result.view(1, -1)  # [1, 16]


# ============================================================================
# MultiProcessLauncher
# ============================================================================

class MultiProcessLauncher:
    def __init__(self, world_size, run_process_fn, fn_args=None):
        import multiprocessing
        import uuid
        
        env = os.environ.copy()
        env["WORLD_SIZE"] = str(world_size)
        multiprocessing.set_start_method("spawn", force=True)
        
        INIT_METHOD = "file:///tmp/crypten-rendezvous-{}".format(uuid.uuid1())
        env["RENDEZVOUS"] = INIT_METHOD
        
        self.processes = []
        for rank in range(world_size):
            process = multiprocessing.Process(
                target=self._run_process,
                name=f"process {rank}",
                args=(rank, world_size, env, run_process_fn, fn_args),
            )
            self.processes.append(process)
        
        if ct.mpc.ttp_required():
            ttp_process = multiprocessing.Process(
                target=self._run_process,
                name="TTP",
                args=(world_size, world_size, env, ct.mpc.provider.TTPServer, None),
            )
            self.processes.append(ttp_process)
    
    @classmethod
    def _run_process(cls, rank, world_size, env, run_process_fn, fn_args):
        import logging
        for env_key, env_value in env.items():
            os.environ[env_key] = env_value
        os.environ["RANK"] = str(rank)
        
        orig_logging_level = logging.getLogger().level
        logging.getLogger().setLevel(logging.INFO)
        ct.init()
        logging.getLogger().setLevel(orig_logging_level)
        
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
    
    def terminate(self):
        for process in self.processes:
            process.terminate()


# ============================================================================
# 2PC testfunction
# ============================================================================

def _run_2pc_test(args):
    """2PC testfunction"""
    model_class, input_data, device, output_file = args
    
    rank = ct.comm.get().get_rank()
    
    if rank == 0:
        print(f"\n[Rank {rank}] test: {model_class.__name__}")
    
    # createmodel
    model = model_class().to(device)
    model.eval()
    
    # plaintexttest
    with torch.no_grad():
        output_plain = model(input_data)
    
    if rank == 0:
        print(f"[Rank {rank}] ✓ plaintexttextsuccess, output shape: {output_plain.shape}")
    
    # CrypTen text
    try:
        dummy = torch.randn_like(input_data).to(device)
        encrypted_model = ct.nn.from_pytorch(model, dummy).encrypt().to(device)
        
        if rank == 0:
            print(f"[Rank {rank}] ✓ CrypTen textsuccess")
        
        # text
        input_enc = ct.cryptensor(input_data).to(device)
        
        with ct.no_grad():
            output_enc = encrypted_model(input_enc)
        
        output_2pc = output_enc.get_plain_text()
        
        if rank == 0:
            print(f"[Rank {rank}] ✓ 2PC textsuccess")
        
        # comparisonresult
        if rank == 0:
            max_diff = (output_plain - output_2pc).abs().max().item()
            print(f"[Rank {rank}] text: {max_diff:.6e}")
            
            if max_diff < 1e-3:
                print(f"[Rank {rank}] ✅ testpassed")
            else:
                print(f"[Rank {rank}] ⚠️  precisiontext")
            
            torch.save({
                'success': True,
                'max_diff': max_diff
            }, output_file)
        
    except Exception as e:
        if rank == 0:
            print(f"[Rank {rank}] ❌ testfailed: {str(e)}")
            torch.save({
                'success': False,
                'error': str(e)
            }, output_file)
    
    ct.comm.get().barrier()


# ============================================================================
# texttestfunction
# ============================================================================

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("="*70)
    print("test:torch.cat text 2PC text")
    print("="*70)
    print()
    
    tests = [
        (SimpleCat1D, torch.randn(1, 6), "text 1D horizontal concat"),
        (SimpleCat2D, torch.randn(1, 12), "2D tensor concat"),
        (VerticalCat, torch.randn(1, 16), "text"),
    ]
    
    results = {}
    
    for model_class, input_data, description in tests:
        print(f"test: {description}")
        print("-"*70)
        
        output_file = f'/tmp/test_{model_class.__name__}.pt'
        if os.path.exists(output_file):
            os.remove(output_file)
        
        input_data = input_data.to(device)
        args = (model_class, input_data, device, output_file)
        
        launcher = MultiProcessLauncher(2, _run_2pc_test, args)
        launcher.start()
        launcher.join()
        launcher.terminate()
        
        if os.path.exists(output_file):
            result = torch.load(output_file)
            results[description] = result
        
        print()
    
    # text
    print("="*70)
    print("testtext")
    print("="*70)
    
    for desc, result in results.items():
        status = "✅ passed" if result.get('success', False) else "❌ failed"
        print(f"{desc}: {status}")
        if not result.get('success', False):
            print(f"  error: {result.get('error', 'Unknown')}")
    
    print("="*70)


if __name__ == "__main__":
    main()



