"""
test c2w text 2PC text
verify torch.cat text CrypTen textcorrecttext
"""
import pathlib

import os
import sys
import torch
import torch.nn as nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import crypten as ct


# ============================================================================
# c2w textmodule(text torch.cat text)
# ============================================================================

class C2WConstructor(nn.Module):
    """
    text torch.cat text c2w text(text ScatterND)
    
    input:
        rotation_matrix: [1, 3, 3]
        translation: [1, 3]
    output:
        c2w: [1, 4, 4]
    """
    
    def __init__(self):
        super().__init__()
    
    def forward(self, inputs):
        """
        inputs: tuple of (rotation_matrix, translation)
        """
        if isinstance(inputs, (list, tuple)):
            rotation_matrix, translation = inputs
        else:
            # textinput,assumingtext9textrotation,text3texttranslation
            # texttest
            raise ValueError("inputtext (rotation_matrix, translation) text")
        
        # text [1, 3, 3] -> [3, 3]
        R = rotation_matrix[0]
        
        # text [1, 3] -> [3, 1]
        t = translation[0].unsqueeze(-1)
        
        # text3text [R | t] -> [3, 4]
        top_rows = torch.cat([R, t], dim=-1)
        
        # text [0, 0, 0, 1] -> [1, 4]
        zeros_3 = R[:1, :3] - R[:1, :3]
        one_1 = zeros_3[:, :1] + 1.0
        bottom_row = torch.cat([zeros_3, one_1], dim=-1)
        
        # text [4, 4]
        c2w = torch.cat([top_rows, bottom_row], dim=0)
        
        # text batch text [1, 4, 4]
        return c2w.unsqueeze(0)


# ============================================================================
# text:rotation_6d_to_matrix + c2w text
# ============================================================================

class SimplifiedPosePostprocess(nn.Module):
    """
    text Pose postprocessingmodule(texttest c2w text)
    
    assuminginputtext rotation_matrix [1, 3, 3] text translation [1, 3]
    """
    
    def __init__(self):
        super().__init__()
        self.c2w_constructor = C2WConstructor()
    
    def forward(self, rotation_matrix, translation):
        """
        rotation_matrix: [1, 3, 3]
        translation: [1, 3]
        """
        c2w = self.c2w_constructor((rotation_matrix, translation))
        return c2w


# ============================================================================
# 2PC testfunction
# ============================================================================

def _run_2pc_c2w_test(args):
    """2PC test:c2w text"""
    rotation_matrix, translation, device, output_file = args
    
    rank = ct.comm.get().get_rank()
    
    if rank == 0:
        print(f"\n[Rank {rank}] 🧪 test c2w text 2PC text")
        print(f"[Rank {rank}]   text: torch.cat (text ScatterND)")
    
    # createmodule
    model = SimplifiedPosePostprocess().to(device)
    model.eval()
    
    if rank == 0:
        print(f"[Rank {rank}] ✓ modulecreatecomplete")
    
    # text CrypTen
    if rank == 0:
        print(f"[Rank {rank}] 🔐 text CrypTen model...")
    
    dummy_R = torch.randn(1, 3, 3).to(device)
    dummy_t = torch.randn(1, 3).to(device)
    
    try:
        # text1: text forward textparameters
        # text CrypTen text(textinput)
        
        # texttestplaintexttext
        if rank == 0:
            print(f"[Rank {rank}] 📝 testplaintexttext...")
        
        with torch.no_grad():
            c2w_plaintext = model(rotation_matrix, translation)
        
        if rank == 0:
            print(f"[Rank {rank}] ✓ plaintexttextsuccess")
            print(f"[Rank {rank}]   output shape: {c2w_plaintext.shape}")
            print(f"[Rank {rank}]   c2w text:")
            print(f"{c2w_plaintext[0]}")
        
        # text CrypTen text
        if rank == 0:
            print(f"[Rank {rank}] 🔐 text CrypTen text...")
        
        # text CrypTen from_pytorch textparameters,text
        # createtextinputtextmodule
        
        class C2WConstructorSingleInput(nn.Module):
            def __init__(self):
                super().__init__()
            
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
                
                zeros_3 = R_2d[:1, :3] - R_2d[:1, :3]
                one_1 = zeros_3[:, :1] + 1.0
                bottom_row = torch.cat([zeros_3, one_1], dim=-1)  # [1, 4]
                
                c2w = torch.cat([top_rows, bottom_row], dim=0)  # [4, 4]
                
                return c2w.unsqueeze(0)  # [1, 4, 4]
        
        model_single = C2WConstructorSingleInput().to(device)
        model_single.eval()
        
        # textinputdata
        R_flat = rotation_matrix.view(1, -1)  # [1, 9]
        t_flat = translation  # [1, 3]
        input_combined = torch.cat([R_flat, t_flat], dim=-1)  # [1, 12]
        
        if rank == 0:
            print(f"[Rank {rank}]   input shape: {input_combined.shape}")
        
        # text CrypTen
        dummy_combined = torch.randn(1, 12).to(device)
        encrypted_model = ct.nn.from_pytorch(model_single, dummy_combined).encrypt().to(device)
        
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
            print(f"[Rank {rank}] ✓ 2PC textcomplete")
            print(f"[Rank {rank}]   textoutput shape: {c2w_decrypted.shape}")
        
        # comparisonresult
        if rank == 0:
            print(f"[Rank {rank}] 📊 comparisonplaintext vs 2PC result...")
            
            max_diff = (c2w_plaintext - c2w_decrypted).abs().max().item()
            mean_diff = (c2w_plaintext - c2w_decrypted).abs().mean().item()
            
            print(f"[Rank {rank}]   text: {max_diff:.6e}")
            print(f"[Rank {rank}]   text: {mean_diff:.6e}")
            
            if max_diff < 1e-3:
                print(f"[Rank {rank}] ✅ precisionverifypassed(text 1e-3)")
            else:
                print(f"[Rank {rank}] ⚠️  precisiontext")
        
        # save results
        if rank == 0:
            torch.save({
                'c2w_plaintext': c2w_plaintext,
                'c2w_2pc': c2w_decrypted,
                'max_diff': max_diff,
                'mean_diff': mean_diff,
            }, output_file)
        
    except Exception as e:
        if rank == 0:
            print(f"[Rank {rank}] ❌ testfailed: {str(e)}")
            import traceback
            traceback.print_exc()
    
    ct.comm.get().barrier()


# ============================================================================
# MultiProcessLauncher(texttesttext)
# ============================================================================

class MultiProcessLauncher:
    """2PCtext"""
    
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
            assert process.exitcode == 0, \
                f"{process.name} has non-zero exit code {process.exitcode}"
    
    def terminate(self):
        for process in self.processes:
            process.terminate()


# ============================================================================
# texttestfunction
# ============================================================================

def main():
    """texttestfunction"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("="*70)
    print("test:c2w text 2PC text")
    print("="*70)
    print(f"text: {device}")
    print()
    print("testtext:")
    print("  • text torch.cat text c2w text(text ScatterND)")
    print("  • verify 2PC textcorrecttext")
    print("  • comparisonplaintext vs 2PC resulttextprecision")
    print("="*70)
    print()
    
    # createrandomtestdata
    torch.manual_seed(42)
    rotation_matrix = torch.randn(1, 3, 3).to(device)
    translation = torch.randn(1, 3).to(device)
    
    print("inputdata:")
    print(f"  rotation_matrix shape: {rotation_matrix.shape}")
    print(f"  translation shape: {translation.shape}")
    print()
    
    # textoutputtext
    output_file = '/tmp/c2w_2pc_test_output.pt'
    if os.path.exists(output_file):
        os.remove(output_file)
    
    # 2PC test
    print("text 2PC test...")
    print()
    
    args = (rotation_matrix, translation, device, output_file)
    launcher = MultiProcessLauncher(2, _run_2pc_c2w_test, args)
    
    launcher.start()
    launcher.join()
    launcher.terminate()
    
    # loadtextresult
    if os.path.exists(output_file):
        print()
        print("="*70)
        print("testresult")
        print("="*70)
        
        results = torch.load(output_file)
        
        print(f"plaintext c2w:")
        print(results['c2w_plaintext'][0])
        print()
        
        print(f"2PC c2w:")
        print(results['c2w_2pc'][0])
        print()
        
        print(f"text: {results['max_diff']:.6e}")
        print(f"text: {results['mean_diff']:.6e}")
        print()
        
        if results['max_diff'] < 1e-3:
            print("✅ torch.cat text 2PC textverifypassed!")
        else:
            print("⚠️  precisiontext")
        
        print("="*70)
    else:
        print("❌ textoutputtext")


if __name__ == "__main__":
    main()

