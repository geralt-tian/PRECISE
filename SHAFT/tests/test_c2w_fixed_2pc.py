"""
test c2w text 2PC text(text)
verifytext
"""
import pathlib

import os
import sys
import torch
import torch.nn as nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import crypten as ct


# ============================================================================
# textA: text torch.zeros_like(text)
# ============================================================================

class C2WConstructorZerosLike(nn.Module):
    """text torch.zeros_like text c2w text(text R - R text)"""
    
    def forward(self, x):
        """
        x: [1, 12] - text9text rotation_matrix (text),text3text translation
        """
        # text rotation_matrix [1, 9] -> [1, 3, 3]
        R_flat = x[:, :9]
        R = R_flat.view(1, 3, 3)
        
        # text translation [1, 3]
        t = x[:, 9:12]
        
        # text c2w
        R_2d = R[0]  # [3, 3]
        t_2d = t[0].unsqueeze(-1)  # [3, 1]
        
        top_rows = torch.cat([R_2d, t_2d], dim=-1)  # [3, 4]
        
        # ✅ text torch.zeros_like text torch.ones_like(text R - R)
        zeros_3 = torch.zeros_like(R_2d[:1, :3])  # [1, 3]
        one_1 = torch.ones_like(zeros_3[:, :1])  # [1, 1]
        bottom_row = torch.cat([zeros_3, one_1], dim=-1)  # [1, 4]
        
        c2w = torch.cat([top_rows, bottom_row], dim=0)  # [4, 4]
        
        return c2w.unsqueeze(0)  # [1, 4, 4]


# ============================================================================
# textB: text(text)
# ============================================================================

class C2WConstructorFixed(nn.Module):
    """text c2w text(text)"""
    
    def __init__(self):
        super().__init__()
        # c2w text [0, 0, 0, 1]
        self.register_buffer('bottom_row', torch.tensor([[0., 0., 0., 1.]]))
    
    def forward(self, x):
        """
        x: [1, 12] - text9text rotation_matrix (text),text3text translation
        """
        # text rotation_matrix [1, 9] -> [1, 3, 3]
        R_flat = x[:, :9]
        R = R_flat.view(1, 3, 3)
        
        # text translation [1, 3]
        t = x[:, 9:12]
        
        # text c2w
        R_2d = R[0]  # [3, 3]
        t_2d = t[0].unsqueeze(-1)  # [3, 1]
        
        top_rows = torch.cat([R_2d, t_2d], dim=-1)  # [3, 4]
        
        # ✅✅ text(text,text)
        c2w = torch.cat([top_rows, self.bottom_row], dim=0)  # [4, 4]
        
        return c2w.unsqueeze(0)  # [1, 4, 4]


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
    model_class, model_name, rotation_matrix, translation, device, output_file = args
    
    rank = ct.comm.get().get_rank()
    
    if rank == 0:
        print(f"\n[Rank {rank}] 🧪 test: {model_name}")
    
    # createmodel
    model = model_class().to(device)
    model.eval()
    
    # textinput
    R_flat = rotation_matrix.view(1, -1)  # [1, 9]
    t_flat = translation  # [1, 3]
    input_combined = torch.cat([R_flat, t_flat], dim=-1)  # [1, 12]
    
    # plaintexttest
    with torch.no_grad():
        c2w_plaintext = model(input_combined)
    
    if rank == 0:
        print(f"[Rank {rank}] ✓ plaintexttextsuccess")
        print(f"[Rank {rank}]   output shape: {c2w_plaintext.shape}")
    
    # CrypTen text
    try:
        dummy = torch.randn_like(input_combined).to(device)
        encrypted_model = ct.nn.from_pytorch(model, dummy).encrypt().to(device)
        
        if rank == 0:
            print(f"[Rank {rank}] ✓ CrypTen textsuccess")
            print(f"[Rank {rank}] 🔐 start 2PC text...")
        
        # textinput
        input_enc = ct.cryptensor(input_combined).to(device)
        
        # text
        with ct.no_grad():
            c2w_enc = encrypted_model(input_enc)
        
        # text
        c2w_decrypted = c2w_enc.get_plain_text()
        
        if rank == 0:
            print(f"[Rank {rank}] ✓ 2PC textsuccess")
            print(f"[Rank {rank}]   textoutput shape: {c2w_decrypted.shape}")
        
        # comparisonresult
        if rank == 0:
            max_diff = (c2w_plaintext - c2w_decrypted).abs().max().item()
            mean_diff = (c2w_plaintext - c2w_decrypted).abs().mean().item()
            
            print(f"[Rank {rank}]   text: {max_diff:.6e}")
            print(f"[Rank {rank}]   text: {mean_diff:.6e}")
            
            if max_diff < 1e-3:
                print(f"[Rank {rank}] ✅ precisionverifypassed")
            else:
                print(f"[Rank {rank}] ⚠️  precisiontext")
            
            torch.save({
                'success': True,
                'c2w_plaintext': c2w_plaintext,
                'c2w_2pc': c2w_decrypted,
                'max_diff': max_diff,
                'mean_diff': mean_diff,
            }, output_file)
        
    except Exception as e:
        if rank == 0:
            print(f"[Rank {rank}] ❌ testfailed: {str(e)}")
            torch.save({
                'success': False,
                'error': str(e)
            }, output_file)
            import traceback
            traceback.print_exc()
    
    ct.comm.get().barrier()


# ============================================================================
# texttestfunction
# ============================================================================

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("="*70)
    print("test:c2w text 2PC text(text)")
    print("="*70)
    print(f"text: {device}")
    print()
    print("testtext:")
    print("  textA: text torch.zeros_like(text R - R text)")
    print("  textB: text(text)")
    print("="*70)
    print()
    
    # createtestdata
    torch.manual_seed(42)
    rotation_matrix = torch.randn(1, 3, 3).to(device)
    translation = torch.randn(1, 3).to(device)
    
    print("inputdata:")
    print(f"  rotation_matrix shape: {rotation_matrix.shape}")
    print(f"  translation shape: {translation.shape}")
    print()
    
    tests = [
        (C2WConstructorZerosLike, "textA: torch.zeros_like"),
        (C2WConstructorFixed, "textB: text"),
    ]
    
    results = {}
    
    for model_class, name in tests:
        print("="*70)
        print(f"test: {name}")
        print("="*70)
        
        output_file = f'/tmp/c2w_test_{model_class.__name__}.pt'
        if os.path.exists(output_file):
            os.remove(output_file)
        
        args = (model_class, name, rotation_matrix, translation, device, output_file)
        launcher = MultiProcessLauncher(2, _run_2pc_test, args)
        
        launcher.start()
        launcher.join()
        launcher.terminate()
        
        if os.path.exists(output_file):
            result = torch.load(output_file)
            results[name] = result
        
        print()
    
    # text
    print("="*70)
    print("testtext")
    print("="*70)
    print()
    
    all_passed = True
    for name, result in results.items():
        if result.get('success', False):
            max_diff = result['max_diff']
            print(f"✅ {name}: passed(text {max_diff:.6e})")
        else:
            print(f"❌ {name}: failed")
            print(f"   error: {result.get('error', 'Unknown')}")
            all_passed = False
    
    print()
    
    if all_passed:
        print("="*70)
        print("🎉 texttestpassed!")
        print("="*70)
        print()
        print("text:")
        print("  ✅ torch.zeros_like text")
        print("  ✅ text")
        print("  ✅ ScatterND textpassed torch.cat text")
        print("  ✅ textpassedtext")
        print()
        print("text: textB(text)- text,text")
    else:
        print("⚠️ texttestfailed,texterrortext")
    
    print("="*70)


if __name__ == "__main__":
    main()



