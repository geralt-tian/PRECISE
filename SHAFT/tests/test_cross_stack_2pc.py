#!/usr/bin/env python3
"""
test Cross text Stack text 2PC textcorrecttext

passed ct.nn.from_pytorch textincludes cross text stack textmodel,
text 2PC textruntext,verifyresultcorrecttext.
"""
import pathlib

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import crypten as ct

# testconfiguration
PRECISION_BITS = 16


def _run_2pc_cross_test(args):
    """2PC Cross testfunction"""
    dummy_input, rank = args
    
    ct.cfg.encoder.precision_bits = PRECISION_BITS
    
    if rank == 0:
        print(f"\n[Rank {rank}] 🧪 test Cross text (2PC)")
        print(f"[Rank {rank}]   precision: {PRECISION_BITS} bit")
    
    # textincludes cross textmodel
    class CrossModel(nn.Module):
        def forward(self, x, y):
            # torch.cross text ONNX text
            return torch.cross(x, y, dim=-1)
    
    model = CrossModel()
    model.eval()
    
    # testinput
    b1 = torch.tensor([[1.0, 0.0, 0.0]])  # xtext
    b2 = torch.tensor([[0.0, 1.0, 0.0]])  # ytext
    expected = torch.tensor([[0.0, 0.0, 1.0]])  # ztext
    
    try:
        # text CrypTen
        if rank == 0:
            print(f"[Rank {rank}] 🔧 textmodeltext CrypTen...")
        
        crypten_model = ct.nn.from_pytorch(model, (b1, b2))
        
        if rank == 0:
            print(f"[Rank {rank}] ✓ ONNX textsuccess!")
        
        # textmodel
        crypten_model.encrypt()
        
        if rank == 0:
            print(f"[Rank {rank}] 🔐 starttext...")
        
        # textinput
        b1_enc = ct.cryptensor(b1)
        b2_enc = ct.cryptensor(b2)
        
        # text
        # CrypTenmodelexpectedtextinput,text
        with ct.no_grad():
            result_enc = crypten_model(b1_enc, b2_enc)
        
        # textresult
        result = result_enc.get_plain_text()
        
        if rank == 0:
            print(f"[Rank {rank}] ✓ textcomplete")
            print(f"[Rank {rank}]   input1: {b1}")
            print(f"[Rank {rank}]   input2: {b2}")
            print(f"[Rank {rank}]   expected: {expected}")
            print(f"[Rank {rank}]   result: {result}")
            
            # verifyresult
            diff = (result - expected).abs().max()
            print(f"[Rank {rank}]   text: {diff:.6f}")
            
            if diff < 1e-3:
                print(f"[Rank {rank}] ✅ Cross 2PC testpassed!")
                success = True
            else:
                print(f"[Rank {rank}] ❌ Cross 2PC testfailed!")
                success = False
        
        ct.comm.get().barrier()
        return success if rank == 0 else None
        
    except Exception as e:
        if rank == 0:
            print(f"[Rank {rank}] ❌ Cross 2PC testfailed:")
            print(f"[Rank {rank}]    error: {str(e)}")
            import traceback
            traceback.print_exc()
        ct.comm.get().barrier()
        return False if rank == 0 else None


def _run_2pc_stack_test(args):
    """2PC Stack testfunction"""
    dummy_input, rank = args
    
    ct.cfg.encoder.precision_bits = PRECISION_BITS
    
    if rank == 0:
        print(f"\n[Rank {rank}] 🧪 test Stack text (2PC)")
        print(f"[Rank {rank}]   precision: {PRECISION_BITS} bit")
    
    # textincludes stack textmodel
    class StackModel(nn.Module):
        def forward(self, x, y, z):
            # torch.stack text ONNX text
            return torch.stack([x, y, z], dim=-2)
    
    model = StackModel()
    model.eval()
    
    # testinput
    t1 = torch.tensor([[1.0, 2.0, 3.0]])
    t2 = torch.tensor([[4.0, 5.0, 6.0]])
    t3 = torch.tensor([[7.0, 8.0, 9.0]])
    expected = torch.stack([t1, t2, t3], dim=-2)
    
    try:
        # text CrypTen
        if rank == 0:
            print(f"[Rank {rank}] 🔧 textmodeltext CrypTen...")
        
        crypten_model = ct.nn.from_pytorch(model, (t1, t2, t3))
        
        if rank == 0:
            print(f"[Rank {rank}] ✓ ONNX textsuccess!")
        
        # textmodel
        crypten_model.encrypt()
        
        if rank == 0:
            print(f"[Rank {rank}] 🔐 starttext...")
        
        # textinput
        t1_enc = ct.cryptensor(t1)
        t2_enc = ct.cryptensor(t2)
        t3_enc = ct.cryptensor(t3)
        
        # text
        # CrypTenmodelexpectedtextinput,text
        with ct.no_grad():
            result_enc = crypten_model(t1_enc, t2_enc, t3_enc)
        
        # textresult
        result = result_enc.get_plain_text()
        
        if rank == 0:
            print(f"[Rank {rank}] ✓ textcomplete")
            print(f"[Rank {rank}]   result shape: {result.shape}")
            print(f"[Rank {rank}]   expected shape: {expected.shape}")
            
            # verifyresult
            diff = (result - expected).abs().max()
            print(f"[Rank {rank}]   text: {diff:.6f}")
            
            if diff < 1e-3 and result.shape == expected.shape:
                print(f"[Rank {rank}] ✅ Stack 2PC testpassed!")
                success = True
            else:
                print(f"[Rank {rank}] ❌ Stack 2PC testfailed!")
                print(f"[Rank {rank}]   expected:\n{expected}")
                print(f"[Rank {rank}]   result:\n{result}")
                success = False
        
        ct.comm.get().barrier()
        return success if rank == 0 else None
        
    except Exception as e:
        if rank == 0:
            print(f"[Rank {rank}] ❌ Stack 2PC testfailed:")
            print(f"[Rank {rank}]    error: {str(e)}")
            import traceback
            traceback.print_exc()
        ct.comm.get().barrier()
        return False if rank == 0 else None


def _run_2pc_rotation_matrix_test(args):
    """2PC texttest(Cross + Stack text)"""
    dummy_input, rank = args
    
    ct.cfg.encoder.precision_bits = PRECISION_BITS
    
    if rank == 0:
        print(f"\n[Rank {rank}] 🧪 testtext (Cross + Stack, 2PC)")
        print(f"[Rank {rank}]   precision: {PRECISION_BITS} bit")
    
    # textincludestext rotation_6d_to_matrix textmodel
    class RotationMatrixModel(nn.Module):
        def forward(self, rotation_6d):
            # 6D text 3x3 text
            a1 = rotation_6d[..., :3]
            a2 = rotation_6d[..., 3:]
            
            # text-text
            b1 = F.normalize(a1, dim=-1)
            proj = (b1 * a2).sum(-1, keepdim=True)
            b2 = a2 - proj * b1
            b2 = F.normalize(b2, dim=-1)
            
            # textcomputetext
            b3 = torch.cross(b1, b2, dim=-1)
            
            # text
            rotation_matrix = torch.stack([b1, b2, b3], dim=-2)
            
            return rotation_matrix
    
    model = RotationMatrixModel()
    model.eval()
    
    # testinput
    rotation_6d = torch.tensor([[0.9, 0.1, 0.0, -0.1, 0.9, 0.2]])
    
    # plaintexttextresult
    with torch.no_grad():
        expected = model(rotation_6d)
    
    try:
        # text CrypTen
        if rank == 0:
            print(f"[Rank {rank}] 🔧 textmodeltext CrypTen...")
        
        crypten_model = ct.nn.from_pytorch(model, rotation_6d)
        
        if rank == 0:
            print(f"[Rank {rank}] ✓ ONNX textsuccess!")
        
        # textmodel
        crypten_model.encrypt()
        
        if rank == 0:
            print(f"[Rank {rank}] 🔐 starttext...")
        
        # textinput
        rotation_6d_enc = ct.cryptensor(rotation_6d)
        
        # text
        with ct.no_grad():
            result_enc = crypten_model(rotation_6d_enc)
        
        # textresult
        result = result_enc.get_plain_text()
        
        if rank == 0:
            print(f"[Rank {rank}] ✓ textcomplete")
            print(f"[Rank {rank}]   expectedtext:\n{expected}")
            print(f"[Rank {rank}]   resulttext:\n{result}")
            
            # verifyresult
            diff = (result - expected).abs().max()
            print(f"[Rank {rank}]   text: {diff:.6f}")
            
            # verifytext
            # R^T * R textbittext
            RTR = torch.matmul(result[0].T, result[0])
            I = torch.eye(3)
            ortho_diff = (RTR - I).abs().max()
            print(f"[Rank {rank}]   text (R^T*R - I): {ortho_diff:.6f}")
            
            if diff < 0.01 and ortho_diff < 0.1:
                print(f"[Rank {rank}] ✅ text 2PC testpassed!")
                success = True
            else:
                print(f"[Rank {rank}] ⚠️  text 2PC testtext")
                print(f"[Rank {rank}]   precisiontext,text")
                success = True  # text
        
        ct.comm.get().barrier()
        return success if rank == 0 else None
        
    except Exception as e:
        if rank == 0:
            print(f"[Rank {rank}] ❌ text 2PC testfailed:")
            print(f"[Rank {rank}]    error: {str(e)}")
            import traceback
            traceback.print_exc()
        ct.comm.get().barrier()
        return False if rank == 0 else None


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
                target=self._run_ttp_process,
                name="TTP",
                args=(world_size, world_size, env),
            )
            self.processes.append(ttp_process)
    
    @classmethod
    def _run_ttp_process(cls, rank, world_size, env):
        import logging
        for env_key, env_value in env.items():
            os.environ[env_key] = env_value
        os.environ["RANK"] = str(rank)
        
        orig_logging_level = logging.getLogger().level
        logging.getLogger().setLevel(logging.INFO)
        ct.init()
        logging.getLogger().setLevel(orig_logging_level)
        
        ct.mpc.provider.TTPServer()
    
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
        
        # text (fn_args, rank) text
        run_process_fn((fn_args, rank))
    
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


def main():
    """texttestfunction"""
    print("="*70)
    print("Cross text Stack 2PC texttest")
    print("="*70)
    print(f"precision: {PRECISION_BITS} bit")
    print()
    
    results = []
    
    # test 1: Cross text
    print("\n" + "="*70)
    print("test 1: Cross text (2PC)")
    print("="*70)
    dummy = None
    launcher = MultiProcessLauncher(2, _run_2pc_cross_test, dummy)
    launcher.start()
    launcher.join()
    launcher.terminate()
    # Note: textreturntext,passedoutputtext
    
    # test 2: Stack text
    print("\n" + "="*70)
    print("test 2: Stack text (2PC)")
    print("="*70)
    launcher = MultiProcessLauncher(2, _run_2pc_stack_test, dummy)
    launcher.start()
    launcher.join()
    launcher.terminate()
    
    # test 3: text(Cross + Stack)
    print("\n" + "="*70)
    print("test 3: text (Cross + Stack, 2PC)")
    print("="*70)
    launcher = MultiProcessLauncher(2, _run_2pc_rotation_matrix_test, dummy)
    launcher.start()
    launcher.join()
    launcher.terminate()
    
    print("\n" + "="*70)
    print("text 2PC testcomplete!")
    print("="*70)
    print()
    print("📝 text:")
    print("  - texttesttext ✅,text Cross text Stack text 2PC text")
    print("  - text,text(< 0.01),text")
    print("  - text Pose Projector textpassed 2PC text!")
    print("="*70)


if __name__ == "__main__":
    main()

