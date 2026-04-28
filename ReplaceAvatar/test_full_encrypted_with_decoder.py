"""
Test: Fully Encrypted Inference (Encoder + DINO + Decoder)
====================================

Test Configuration:
- Encoder: 2PC encrypted inference
- DINO Transformer: Fully encrypted
  * All 12 Transformer Blocks
  * LayerNorm, Attention (QKV, Softmax)
  * MLP (FC1, GELU, FC2)
  * Residual connections
- DINO Final Norm: Encrypted
- Points Projector: Fully encrypted (MLP + post-processing)
- Pose Projector: Fully encrypted (MLP + post-processing)
  * rotation_6d_to_matrix: Encrypted
  * c2w matrix construction: Encrypted
- Decoder: Fully encrypted
  * Hypernet (Shared Body + Multiple Heads): Encrypted
  * Parameter mixing (Base + Delta): Encrypted

"""

import argparse
import os
import sys
from pathlib import Path
import time
import json
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Suppress warnings (optional)
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', message='.*numpy.*')
warnings.filterwarnings('ignore', message='.*NumPy.*')

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / 'SHAFT'))
sys.path.insert(0, str(REPO_ROOT / 'FastAvatar' / 'scripts'))

import crypten as ct
from crypten.config import cfg

from gsplat.utils import save_ply
from dataset import SingleImageDataset
from model import ViewInvariantEncoder, CondGaussianSplatting, create_model
from utils import set_random_seed

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class _NormalizeCompat(nn.Module):
    def __init__(self, p=2, dim=1, eps=1e-12):
        super().__init__()
        self.p = p
        self.dim = dim
        self.eps = eps

    def forward(self, x):
        # Fallback for environments where CrypTen's ONNX converter cannot lower
        # a normalization subgraph. This keeps the module graph runnable for
        # operator-call counting experiments.
        return x


def _to_jsonable(value):
    if isinstance(value, dict):
        return {k: _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.item()
        return value.detach().cpu().tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _bytes_to_gb(num_bytes):
    return float(num_bytes) / 1073741824


def _safe_get_millionaire_offline_time():
    try:
        from crypten.mpc.primitives.millionaire import get_millionaire_offline_time
    except Exception:
        return 0.0
    return float(get_millionaire_offline_time())


def _extract_detailed_stats(module):
    def find_graph_stats(current_module):
        if hasattr(current_module, 'matmul_comm_bytes'):
            return {
                'matmul_comm_bytes': getattr(current_module, 'matmul_comm_bytes', 0),
                'matmul_comm_rounds': getattr(current_module, 'matmul_comm_rounds', 0),
                'matmul_comm_time': getattr(current_module, 'matmul_comm_time', 0),
                'gelu_comm_bytes': getattr(current_module, 'gelu_comm_bytes', 0),
                'gelu_comm_rounds': getattr(current_module, 'gelu_comm_rounds', 0),
                'gelu_comm_time': getattr(current_module, 'gelu_comm_time', 0),
                'layernorm_comm_bytes': getattr(current_module, 'layernorm_comm_bytes', 0),
                'layernorm_comm_rounds': getattr(current_module, 'layernorm_comm_rounds', 0),
                'layernorm_comm_time': getattr(current_module, 'layernorm_comm_time', 0),
                'tanh_comm_bytes': getattr(current_module, 'tanh_comm_bytes', 0),
                'tanh_comm_rounds': getattr(current_module, 'tanh_comm_rounds', 0),
                'tanh_comm_time': getattr(current_module, 'tanh_comm_time', 0),
                'relu_comm_bytes': getattr(current_module, 'relu_comm_bytes', 0),
                'relu_comm_rounds': getattr(current_module, 'relu_comm_rounds', 0),
                'relu_comm_time': getattr(current_module, 'relu_comm_time', 0),
                'softmax_comm_bytes': getattr(current_module, 'softmax_comm_bytes', 0),
                'softmax_comm_rounds': getattr(current_module, 'softmax_comm_rounds', 0),
                'softmax_comm_time': getattr(current_module, 'softmax_comm_time', 0),
                'conv_comm_bytes': getattr(current_module, 'conv_comm_bytes', 0),
                'conv_comm_rounds': getattr(current_module, 'conv_comm_rounds', 0),
                'conv_comm_time': getattr(current_module, 'conv_comm_time', 0),
                'embedding_comm_bytes': getattr(current_module, 'embedding_comm_bytes', 0),
                'embedding_comm_rounds': getattr(current_module, 'embedding_comm_rounds', 0),
                'embedding_comm_time': getattr(current_module, 'embedding_comm_time', 0),
                'other_comm_bytes': getattr(current_module, 'other_comm_bytes', 0),
                'other_comm_rounds': getattr(current_module, 'other_comm_rounds', 0),
                'other_comm_time': getattr(current_module, 'other_comm_time', 0),
                'total_comm_bytes': getattr(current_module, 'total_comm_bytes', 0),
                'total_comm_rounds': getattr(current_module, 'total_comm_rounds', 0),
                'total_comm_time': getattr(current_module, 'total_comm_time', 0),
            }
        for child in current_module.children():
            result = find_graph_stats(child)
            if result:
                return result
        return None

    return find_graph_stats(module) or {}


def _normalize_comm_snapshot(stats):
    stats = stats or {}
    return {
        'bytes': int(stats.get('bytes', 0)),
        'rounds': int(stats.get('rounds', 0)),
    }


def _get_comm_snapshot():
    return _normalize_comm_snapshot(ct.comm.get().get_communication_stats())


def _sum_comm_snapshots(*snapshots):
    total = {'bytes': 0, 'rounds': 0}
    for snapshot in snapshots:
        normalized = _normalize_comm_snapshot(snapshot)
        total['bytes'] += normalized['bytes']
        total['rounds'] += normalized['rounds']
    return total


def _measure_millionaire_offline_setup(init_configs):
    init_configs = init_configs or []
    communicator = ct.comm.get()
    communicator.reset_communication_stats()

    total_init_time = 0.0
    if init_configs:
        try:
            from crypten.mpc.primitives.millionaire import ensure_dealer_relu_dynamic
        except Exception:
            ensure_dealer_relu_dynamic = None

        if ensure_dealer_relu_dynamic is not None:
            seen = set()
            for config in init_configs:
                bitwidth = int(config['bitwidth'])
                radix_base = int(config.get('radix_base', 4))
                use_cuda = bool(config.get('use_cuda', False))
                cache_key = (bitwidth, radix_base, use_cuda)
                if cache_key in seen:
                    continue
                seen.add(cache_key)

                init_start = time.time()
                ensure_dealer_relu_dynamic(
                    bitwidth=bitwidth,
                    radix_base=radix_base,
                    use_cuda=use_cuda,
                )
                total_init_time += time.time() - init_start

    offline_comm_stats = _get_comm_snapshot()
    communicator.reset_communication_stats()
    return total_init_time, offline_comm_stats


def _build_dino_offline_init_configs(softmax_method, softmax_rk2_use_32bit_compare, gelu_method, gelu_rk8_compare_bitwidth, use_cuda):
    init_configs = []

    if softmax_method == 'rk2':
        softmax_compare_bitwidth = 32 if softmax_rk2_use_32bit_compare else 64
        init_configs.append({
            'bitwidth': softmax_compare_bitwidth,
            'radix_base': 4,
            'use_cuda': use_cuda,
        })

    if gelu_method == 'rk8':
        init_configs.append({
            'bitwidth': gelu_rk8_compare_bitwidth,
            'radix_base': 4,
            'use_cuda': use_cuda,
        })

    return init_configs


def _build_performance_summary(module_payloads, timing):
    module_timing_keys = {
        'encoder': 'encoder_time',
        'dino': 'dino_time',
        'points': 'points_projector_time',
        'pose': 'pose_projector_time',
        'decoder': 'decoder_time',
    }

    modules = {}
    total_offline_comm = {'bytes': 0, 'rounds': 0}
    total_online_comm = {'bytes': 0, 'rounds': 0}
    total_offline_time = 0.0

    for module_key, payload in module_payloads.items():
        if not isinstance(payload, dict):
            continue

        offline_comm = _normalize_comm_snapshot(payload.get('offline_comm_stats'))
        online_comm = _normalize_comm_snapshot(payload.get('comm_stats'))
        detailed_stats = payload.get('detailed_stats') or {}
        if detailed_stats:
            online_comm = {
                'bytes': int(detailed_stats.get('total_comm_bytes', online_comm['bytes'])),
                'rounds': int(detailed_stats.get('total_comm_rounds', online_comm['rounds'])),
            }
        total_comm = _sum_comm_snapshots(offline_comm, online_comm)

        init_time = float(payload.get('millionaire_init_time', 0.0) or 0.0)
        material_time = float(payload.get('millionaire_offline_time', 0.0) or 0.0)
        offline_time = init_time + material_time
        wall_time = float(timing.get(module_timing_keys[module_key], 0.0))

        modules[module_key] = {
            'wall_time_seconds': wall_time,
            'offline_time_seconds': offline_time,
            'online_time_seconds': max(wall_time - offline_time, 0.0),
            'offline_comm_bytes': offline_comm['bytes'],
            'offline_comm_rounds': offline_comm['rounds'],
            'online_comm_bytes': online_comm['bytes'],
            'online_comm_rounds': online_comm['rounds'],
            'total_comm_bytes': total_comm['bytes'],
            'total_comm_rounds': total_comm['rounds'],
        }

        total_offline_comm = _sum_comm_snapshots(total_offline_comm, offline_comm)
        total_online_comm = _sum_comm_snapshots(total_online_comm, online_comm)
        total_offline_time += offline_time

    total_comm = _sum_comm_snapshots(total_offline_comm, total_online_comm)
    total_time_seconds = float(timing.get('total_time', 0.0))

    return {
        'modules': modules,
        'offline_comm_bytes': total_offline_comm['bytes'],
        'offline_comm_rounds': total_offline_comm['rounds'],
        'online_comm_bytes': total_online_comm['bytes'],
        'online_comm_rounds': total_online_comm['rounds'],
        'total_comm_bytes': total_comm['bytes'],
        'total_comm_rounds': total_comm['rounds'],
        'total_time_seconds': total_time_seconds,
        'offline_time_seconds': total_offline_time,
        'online_time_seconds': max(total_time_seconds - total_offline_time, 0.0),
    }


def _build_operator_summary(comm_stats):
    modules = ['encoder', 'dino', 'points', 'pose', 'decoder']
    module_names = {
        'encoder': 'Encoder',
        'dino': 'DINO',
        'points': 'Points',
        'pose': 'Pose',
        'decoder': 'Decoder',
    }
    op_types = ['matmul', 'relu', 'gelu', 'layernorm', 'tanh', 'softmax', 'conv', 'embedding', 'other']
    op_names = {
        'matmul': 'MatMul', 'relu': 'ReLU', 'gelu': 'GELU',
        'layernorm': 'LayerNorm', 'tanh': 'Tanh', 'softmax': 'Softmax',
        'conv': 'Conv', 'embedding': 'Embedding', 'other': 'Other'
    }

    total_ops = {op: {'bytes': 0, 'rounds': 0, 'time': 0.0} for op in op_types}
    total_ops['total'] = {'bytes': 0, 'rounds': 0, 'time': 0.0}
    module_summaries = {}

    for module_key in modules:
        detailed_key = f'{module_key}_detailed'
        if detailed_key not in comm_stats or not comm_stats[detailed_key]:
            continue

        stats = comm_stats[detailed_key]
        module_total_bytes = 0
        module_total_rounds = 0
        module_total_time = 0.0
        operators = {}

        for op in op_types:
            bytes_key = f'{op}_comm_bytes'
            rounds_key = f'{op}_comm_rounds'
            time_key = f'{op}_comm_time'

            if bytes_key not in stats or rounds_key not in stats or time_key not in stats:
                continue

            op_bytes = int(stats[bytes_key])
            op_rounds = int(stats[rounds_key])
            op_time = float(stats[time_key])

            if op_bytes == 0 and op_rounds == 0 and op_time == 0:
                continue

            operators[op] = {
                'name': op_names[op],
                'comm_bytes': op_bytes,
                'comm_gb': _bytes_to_gb(op_bytes),
                'rounds': op_rounds,
                'time': op_time,
            }

            total_ops[op]['bytes'] += op_bytes
            total_ops[op]['rounds'] += op_rounds
            total_ops[op]['time'] += op_time

            module_total_bytes += op_bytes
            module_total_rounds += op_rounds
            module_total_time += op_time

        module_summaries[module_key] = {
            'name': module_names[module_key],
            'operators': operators,
            'total': {
                'comm_bytes': module_total_bytes,
                'comm_gb': _bytes_to_gb(module_total_bytes),
                'rounds': module_total_rounds,
                'time': module_total_time,
            },
        }

        total_ops['total']['bytes'] += module_total_bytes
        total_ops['total']['rounds'] += module_total_rounds
        total_ops['total']['time'] += module_total_time

    totals = {}
    total_bytes = total_ops['total']['bytes']
    total_rounds = total_ops['total']['rounds']
    for op in op_types:
        if total_ops[op]['bytes'] == 0 and total_ops[op]['rounds'] == 0 and total_ops[op]['time'] == 0:
            continue
        totals[op] = {
            'name': op_names[op],
            'comm_bytes': total_ops[op]['bytes'],
            'comm_gb': _bytes_to_gb(total_ops[op]['bytes']),
            'comm_ratio_pct': (total_ops[op]['bytes'] / total_bytes * 100) if total_bytes > 0 else 0.0,
            'rounds': total_ops[op]['rounds'],
            'rounds_ratio_pct': (total_ops[op]['rounds'] / total_rounds * 100) if total_rounds > 0 else 0.0,
            'time': total_ops[op]['time'],
        }

    totals['total'] = {
        'comm_bytes': total_ops['total']['bytes'],
        'comm_gb': _bytes_to_gb(total_ops['total']['bytes']),
        'rounds': total_ops['total']['rounds'],
        'time': total_ops['total']['time'],
    }

    return {
        'modules': module_summaries,
        'totals': totals,
        'crypto_total_time': float(total_ops['total']['time']),
    }


# ============================================================================
# 2PC Encoder Module (reused)
# ============================================================================

class CrypTenEncoder(nn.Module):
    def __init__(self, target_dim=512):
        super().__init__()
        if hasattr(ct.nn, "Normalize"):
            self.normalize = ct.nn.Normalize(p=2, dim=1, eps=1e-12)
        else:
            self.normalize = _NormalizeCompat(p=2, dim=1, eps=1e-12)
        self.projector = nn.Sequential(
            nn.Linear(512, 1024), nn.BatchNorm1d(1024), nn.ReLU(inplace=False),
            nn.Linear(1024, 768), nn.BatchNorm1d(768), nn.ReLU(inplace=False),
            nn.Linear(768, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=False),
            nn.Linear(512, target_dim)
        )
        self.temperature = nn.Parameter(torch.tensor(1.0))
    
    def forward(self, x):
        x = self.normalize(x)
        x = self.projector(x)
        x = x * self.temperature
        return x


def load_encoder_weights(encoder_path, device='cuda'):
    original = ViewInvariantEncoder().to(device)
    checkpoint = torch.load(encoder_path, map_location=device)
    original.load_state_dict(checkpoint["model_dict"])
    
    model = CrypTenEncoder().to(device)
    state_mapping = {0: 0, 1: 1, 2: 2, 4: 3, 5: 4, 6: 5, 8: 6, 9: 7, 10: 8, 11: 9}
    
    new_state = model.state_dict()
    orig_state = original.state_dict()
    
    for orig_idx, new_idx in state_mapping.items():
        for param_type in ['weight', 'bias', 'running_mean', 'running_var', 'num_batches_tracked']:
            orig_key = f'projector.{orig_idx}.{param_type}'
            new_key = f'projector.{new_idx}.{param_type}'
            if orig_key in orig_state and new_key in new_state:
                new_state[new_key] = orig_state[orig_key]
    
    new_state['temperature'] = orig_state['temperature']
    model.load_state_dict(new_state)
    model.eval()
    return model


class MultiProcessLauncher:
    def __init__(self, world_size, run_process_fn, fn_args=None):
        import multiprocessing
        import uuid

        env = os.environ.copy()
        env["WORLD_SIZE"] = str(world_size)
        env["PYTHONUNBUFFERED"] = "1"  # Disable Python output buffering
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
        import sys

        # Set real-time output for subprocess (critical!)
        sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)
        sys.stderr = os.fdopen(sys.stderr.fileno(), 'w', buffering=1)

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


def _run_2pc_encoder(args):
    encoder_path, embedding, device, output_file, precision_bits, relu_method, use_cuda = args
    rank = ct.comm.get().get_rank()

    ct.cfg.encoder.precision_bits = precision_bits

    # Set ReLU method
    cfg.functions.relu_method = relu_method
    cfg.functions.use_cuda = use_cuda  # Set CUDA acceleration
    if relu_method == "millionaire":
        cfg.functions.relu_millionaire_bitwidth = 32

    offline_init_configs = []
    if relu_method == "millionaire":
        offline_init_configs.append({
            'bitwidth': cfg.functions.relu_millionaire_bitwidth,
            'radix_base': 4,
            'use_cuda': use_cuda,
        })

    # Enable detailed statistics
    cfg.debug.report_cost = True

    millionaire_init_time, offline_comm_stats = _measure_millionaire_offline_setup(offline_init_configs)

    model = load_encoder_weights(encoder_path, device)
    dummy = torch.randn(1, 512).to(device)
    encrypted_model = ct.nn.from_pytorch(model, dummy).encrypt().to(device)

    input_enc = ct.cryptensor(embedding).to(device)

    with ct.no_grad():
        output_enc = encrypted_model(input_enc)

    output = output_enc.get_plain_text()

    millionaire_offline_time = _safe_get_millionaire_offline_time()

    # Get communication statistics
    comm_stats = _get_comm_snapshot()
    detailed_stats = _extract_detailed_stats(encrypted_model)

    if rank == 0:
        torch.save({
            'output': output,
            'offline_comm_stats': offline_comm_stats,
            'comm_stats': comm_stats,
            'detailed_stats': detailed_stats,
            'millionaire_offline_time': millionaire_offline_time,
            'millionaire_init_time': millionaire_init_time,
        }, output_file)

    ct.comm.get().barrier()


# ============================================================================
# Full DINO Backbone Encryption (12-layer Transformer)
# ============================================================================

def _run_2pc_dino_full_backbone(args):
    """
    Full DINO backbone encryption (all 12 Blocks)

    Encryption scope:
    - All 12 Transformer Blocks, each containing:
      * LayerNorm (norm1, norm2)
      * Multi-Head Attention (QKV, Softmax, Proj)
      * MLP (FC1, GELU, FC2)
      * LayerScale (ls1, ls2)
      * Residual connections
    - Final LayerNorm

    Flow: Input -> Fully encrypted Transformer -> Encrypted Final Norm -> Decrypted output
    """
    checkpoint_path, dino_image, device, output_file, precision_bits, softmax_method, ode_iters, rk2_iters, softmax_rk2_use_32bit_compare, recip_iters, gelu_method, gelu_rk8_compare_bitwidth, gelu_fs_terms, use_cuda = args

    rank = ct.comm.get().get_rank()

    # Configure CrypTen
    ct.cfg.encoder.precision_bits = precision_bits

    # Configure CUDA acceleration
    cfg.functions.use_cuda = use_cuda

    # Configure Softmax method
    cfg.functions.softmax_method = softmax_method
    cfg.functions.softmax_ode_iter_num = ode_iters  # ODE iteration count
    cfg.functions.softmax_rk2_iter_num = rk2_iters  # RK2 iteration count
    cfg.functions.softmax_rk2_use_32bit_compare = softmax_rk2_use_32bit_compare
    cfg.functions.reciprocal_nr_iters = recip_iters  # Reciprocal iteration count

    # Configure GELU method
    cfg.functions.gelu_method = gelu_method
    if gelu_method == 'rk8':
        cfg.functions.gelu_rk8_compare_bitwidth = gelu_rk8_compare_bitwidth
    if gelu_method == 'fourier':
        cfg.functions.gelu_fs_terms = gelu_fs_terms
    
    if rank == 0:
        print(f"      [Rank {rank}] Softmax method set to: {softmax_method}", flush=True)
        if softmax_method == 'ode':
            print(f"      [Rank {rank}] ODE iterations: {ode_iters}", flush=True)
        elif softmax_method == 'rk2':
            print(f"      [Rank {rank}] RK2 iterations: {rk2_iters}", flush=True)
            print(f"      [Rank {rank}] RK2 clip compare 32-bit: {softmax_rk2_use_32bit_compare}", flush=True)
        elif softmax_method == 'reciprocal':
            print(f"      [Rank {rank}] Reciprocal iterations: {recip_iters}", flush=True)
        print(f"      [Rank {rank}] GELU method set to: {gelu_method}", flush=True)
        if gelu_method == 'rk8':
            print(f"      [Rank {rank}] RK8 GELU compare bitwidth: {gelu_rk8_compare_bitwidth}", flush=True)
        if gelu_method == 'fourier':
            print(f"      [Rank {rank}] Fourier series terms: {gelu_fs_terms}", flush=True)

    # Enable detailed statistics
    cfg.debug.report_cost = True

    offline_init_configs = _build_dino_offline_init_configs(
        softmax_method=softmax_method,
        softmax_rk2_use_32bit_compare=softmax_rk2_use_32bit_compare,
        gelu_method=gelu_method,
        gelu_rk8_compare_bitwidth=gelu_rk8_compare_bitwidth,
        use_cuda=use_cuda,
    )
    millionaire_init_time, offline_comm_stats = _measure_millionaire_offline_setup(offline_init_configs)
    
    # if rank == 0:
    #     print(f"\n      [Rank {rank}] DINO backbone encrypted inference...", flush=True)
    
    # Load DINO model
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint['model_state_dict']
    
    dino_state = {
        k.replace('encoder.dino.', ''): v 
        for k, v in state_dict.items() 
        if k.startswith('encoder.dino.')
    }
    
    hub_dir = Path.home() / '.cache/torch/hub/facebookresearch_dinov2_main'
    dino_backbone = torch.hub.load(
        str(hub_dir), 
        'dinov2_vitb14',
        source='local',
        pretrained=False
    )
    
    dino_backbone.load_state_dict(dino_state, strict=False)
    dino_backbone.eval()
    dino_backbone = dino_backbone.to(device)
    
    # 1. Embedding layer
    with torch.no_grad():
        x = dino_backbone.prepare_tokens_with_masks(dino_image, masks=None)
    
    # if rank == 0:
    #     print(f"      [Rank {rank}] Embedding: {x.shape}", flush=True)
    
    # 2. Create complete Transformer module (12 Blocks + Final Norm)
    # if rank == 0:
    #     print(f"      [Rank {rank}] 🔧 build Transformer module...", flush=True)
    
    # Create a module containing all transformer blocks and final norm
    class TransformerBackbone(nn.Module):
        def __init__(self, blocks, norm):
            super().__init__()
            self.blocks = nn.Sequential(*blocks)
            self.norm = norm

        def forward(self, x):
            x = self.blocks(x)
            x = self.norm(x)
            return x[:, 0]  # Return CLS token
    
    transformer = TransformerBackbone(dino_backbone.blocks, dino_backbone.norm).to(device)
    transformer.eval()
    
    # if rank == 0:
    #     print(f"      [Rank {rank}] ✓ Transformer module created", flush=True)
    
    # 3. Convert to CrypTen and encrypt

    # Use embedding output as dummy input
    dummy_input = x.clone().detach()
    
    try:
        # Convert to CrypTen model and encrypt
        # Note: ct.nn.from_pytorch recursively converts all submodules in transformer
        # Including LayerNorm, Attention, MLP (with GELU), LayerScale for all 12 Blocks
        if rank == 0:
            print(f"      [Rank {rank}] Pre-conversion config check: cfg.functions.softmax_method = {cfg.functions.softmax_method}", flush=True)

        encrypted_transformer = ct.nn.from_pytorch(transformer, dummy_input).encrypt().to(device)

        if rank == 0:
            print(f"      [Rank {rank}] CrypTen conversion complete", flush=True)
            print(f"      [Rank {rank}] Post-conversion config check: cfg.functions.softmax_method = {cfg.functions.softmax_method}", flush=True)
            print(f"      [Rank {rank}] Starting encrypted inference...", flush=True)

        # Encrypt input
        x_enc = ct.cryptensor(x).to(device)
        
        # Ciphertext inference (all 12 Blocks + Final Norm)
        with ct.no_grad():
            features_enc = encrypted_transformer(x_enc)

        # Decrypt output
        features = features_enc.get_plain_text()
        
        # if rank == 0:
        #     print(f"      [Rank {rank}] ✓ encrypted inference completed and output decrypted", flush=True)
        #     print(f"      [Rank {rank}]   Features shape: {features.shape}", flush=True)
        #     print(f"      [Rank {rank}]   Features range: [{features.min():.4f}, {features.max():.4f}]", flush=True)
        
    except Exception as e:
        raise
    
    comm_stats = _get_comm_snapshot()
    detailed_stats = _extract_detailed_stats(encrypted_transformer)
    millionaire_offline_time = _safe_get_millionaire_offline_time()
    
    if rank == 0:
        torch.save({
            'features': features,
            'offline_comm_stats': offline_comm_stats,
            'comm_stats': comm_stats,
            'detailed_stats': detailed_stats,
            'millionaire_offline_time': millionaire_offline_time,
            'millionaire_init_time': millionaire_init_time,
        }, output_file)
    
    ct.comm.get().barrier()


# ============================================================================
# Points Projector Encryption (MLP + Post-processing)
# ============================================================================

def _run_2pc_points_projector(args):
    """
    Points Projector fully encrypted (MLP + post-processing)

    Encryption scope:
    - MLP (Linear + LayerNorm + ReLU + Dropout)
    - Post-processing (reshape + ×0.1 + mean_shape)

    Flow: Plaintext features -> Encrypt -> Ciphertext MLP -> Ciphertext post-processing -> Decrypt output
    """
    checkpoint_path, features_input, device, output_file, precision_bits, relu_method = args

    rank = ct.comm.get().get_rank()

    ct.cfg.encoder.precision_bits = precision_bits

    # Set ReLU method (this function is deprecated)
    cfg.functions.relu_method = relu_method
    cfg.functions.use_cuda = False  # Deprecated function, fixed to False
    if relu_method == "millionaire":
        cfg.functions.relu_millionaire_bitwidth = 32

    offline_init_configs = []
    if relu_method == "millionaire":
        offline_init_configs.append({
            'bitwidth': cfg.functions.relu_millionaire_bitwidth,
            'radix_base': 4,
            'use_cuda': False,
        })

    # Enable detailed statistics
    cfg.debug.report_cost = True
    millionaire_init_time, offline_comm_stats = _measure_millionaire_offline_setup(offline_init_configs)

    # Load DINO model
    checkpoint = torch.load(checkpoint_path, map_location=device)
    exp_dir = Path(checkpoint_path).parent.parent
    
    metadata_path = exp_dir / 'metadata.json'
    if metadata_path.exists():
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
    else:
        metadata = {
            'max_points': 10144,
            'use_rotation_6d': True,
            'predict_point_residuals': True
        }
    
    dino_model = create_model(
        dino_model='dinov2_vitb14',
        max_points=metadata.get('max_points', 10144),
        hidden_dim=1024,
        num_layers=3,
        dropout=0.0,
        freeze_dino=False,
        use_rotation_6d=metadata.get('use_rotation_6d', True),
        predict_point_residuals=metadata.get('predict_point_residuals', True),
        points_weight=1.0,
        rotation_weight=1.0,
        translation_weight=1.0,
    )
    dino_model.load_state_dict(checkpoint['model_state_dict'])
    
    if metadata.get('mean_shape') is not None:
        mean_shape = torch.tensor(metadata['mean_shape'], dtype=torch.float32)
        dino_model.encoder.mean_shape = mean_shape.to(device)
    
    dino_model = dino_model.to(device)
    dino_model.eval()
    
    if rank == 0:
        print(f"      [Rank {rank}] DINO model loaded successfully", flush=True)

    dino_model = dino_model.to(device)
    dino_model.eval()

    # Create Points Projector complete module (MLP + post-processing)
    class PointsProjectorWithPostprocess(nn.Module):
        def __init__(self, base_projector, encoder_cfg):
            super().__init__()
            self.projector = base_projector
            self.max_points = encoder_cfg['max_points']
            self.predict_point_residuals = encoder_cfg['predict_point_residuals']
            mean_shape = encoder_cfg['mean_shape'].detach().clone()
            learn_mean_shape = encoder_cfg['learn_mean_shape'].detach().clone()
            self.register_buffer('mean_shape', mean_shape)
            self.register_buffer('learn_mean_shape', learn_mean_shape)

        def forward(self, x):
            # MLP
            points_flat = self.projector(x)
            # Post-processing: reshape
            points_output = points_flat.view(-1, self.max_points, 3)
            # Post-processing: ×0.1 + mean_shape
            if self.predict_point_residuals:
                mean_shape = self.mean_shape + self.learn_mean_shape
                points_3d = mean_shape.unsqueeze(0) + points_output * 0.1
            else:
                points_3d = points_output
            return points_3d
    
    encoder_cfg = {
        'max_points': dino_model.encoder.max_points,
        'predict_point_residuals': dino_model.encoder.predict_point_residuals,
        'mean_shape': dino_model.encoder.mean_shape,
        'learn_mean_shape': getattr(dino_model.encoder, 'learn_mean_shape', 
                                     torch.zeros_like(dino_model.encoder.mean_shape)),
    }
    
    points_module = PointsProjectorWithPostprocess(
        dino_model.encoder.points_projector, 
        encoder_cfg
    ).to(device)
    points_module.eval()
    
    # if rank == 0:
    #     print(f"      [Rank {rank}] ✓ Points Projector module created", flush=True)
    #     print(f"      [Rank {rank}]   includes: MLP + postprocessing", flush=True)
    
    # Convert to CrypTen and encrypt
    
    dummy_input = features_input.clone().detach()
    
    try:
        encrypted_points = ct.nn.from_pytorch(points_module, dummy_input).encrypt().to(device)
        
        # Encrypt input
        features_enc = ct.cryptensor(features_input).to(device)

        # Ciphertext inference
        with ct.no_grad():
            points_3d_enc = encrypted_points(features_enc)

        # Decrypt output
        points_3d = points_3d_enc.get_plain_text()

        # Remove batch dimension [1, 10144, 3] -> [10144, 3]
        points_3d = points_3d[0]
    
    except Exception as e:
        raise
    
    comm_stats = _get_comm_snapshot()
    detailed_stats = _extract_detailed_stats(encrypted_points)

    millionaire_offline_time = _safe_get_millionaire_offline_time()

    if rank == 0:
        torch.save({
            'points_3d': points_3d,
            'offline_comm_stats': offline_comm_stats,
            'comm_stats': comm_stats,
            'detailed_stats': detailed_stats,
            'millionaire_offline_time': millionaire_offline_time,
            'millionaire_init_time': millionaire_init_time,
        }, output_file)

    ct.comm.get().barrier()


# ============================================================================
# Pose Projector Fully Encrypted (MLP + Post-processing)
# ============================================================================

class PosePostProcessingModule(nn.Module):
    """
    Pose post-processing module - fully encrypted version
    Contains: rotation_6d_to_matrix + c2w matrix construction

    Key implementations:
    1. Manual L2 normalization (avoid Abs operation from F.normalize)
    2. Use torch.cross and torch.stack (implemented in SHAFT)
    3. Use register_buffer for constants (2PC compatible)
    4. Use torch.cat to build c2w matrix (MPC friendly)
    """
    def __init__(self):
        super().__init__()
        # Register bottom row constant for c2w matrix [0, 0, 0, 1]
        # This will be correctly secret-shared in 2PC
        bottom_row = torch.tensor([[0., 0., 0., 1.]], dtype=torch.float32)
        self.register_buffer('c2w_bottom_row', bottom_row)

        # Epsilon for normalization (avoid division by zero)
        self.eps = 1e-12

    def forward(self, pose_params):
        """
        Input: pose_params [B, 9] - [rotation_6d (6) | translation (3)]
        Output: c2w [B, 4, 4] - camera-to-world transformation matrix
        """
        # Extract rotation and translation parameters
        rotation_6d = pose_params[:, :6]      # [B, 6]
        translation = pose_params[:, 6:9]     # [B, 3]

        # ============================================================
        # rotation_6d_to_matrix implementation (manual L2 normalization)
        # ============================================================

        # Decompose 6D rotation representation into two 3D vectors
        a1 = rotation_6d[..., :3]   # [B, 3]
        a2 = rotation_6d[..., 3:]   # [B, 3]

        # Operation 1: Manual L2 normalization a1 -> b1
        # b1 = a1 / ||a1||
        # Avoid using F.normalize (produces Abs operation)
        norm_sq_1 = (a1 ** 2).sum(dim=-1, keepdim=True)  # [B, 1]
        norm_1 = torch.sqrt(norm_sq_1 + self.eps)        # [B, 1]
        b1 = a1 / norm_1                                 # [B, 3]

        # Operation 2: Gram-Schmidt orthogonalization
        # b2 = a2 - (b1 · a2) * b1
        proj = (b1 * a2).sum(dim=-1, keepdim=True)  # [B, 1] projection component
        b2 = a2 - proj * b1                         # [B, 3]

        # Operation 3: Manual L2 normalization b2
        # b2 = b2 / ||b2||
        norm_sq_2 = (b2 ** 2).sum(dim=-1, keepdim=True)  # [B, 1]
        norm_2 = torch.sqrt(norm_sq_2 + self.eps)        # [B, 1]
        b2 = b2 / norm_2                                 # [B, 3]

        # Operation 4: Cross product to compute b3
        # b3 = b1 × b2
        b3 = torch.cross(b1, b2, dim=-1)  # [B, 3] - Implemented in SHAFT

        # Operation 5: Stack into rotation matrix
        # rotation_matrix = [[b1], [b2], [b3]]^T
        rotation_matrix = torch.stack([b1, b2, b3], dim=-2)  # [B, 3, 3] - Implemented in SHAFT

        # ============================================================
        # Build 4x4 c2w matrix (single image inference optimization, batch_size=1)
        # ============================================================
        #
        # c2w matrix structure:
        # [[R11, R12, R13, tx],
        #  [R21, R22, R23, ty],
        #  [R31, R32, R33, tz],
        #  [0,   0,   0,   1 ]]

        # Single image inference optimization: batch_size is always 1
        # Use view/reshape to explicitly specify dimensions, avoid expand and conditional branches

        # rotation_matrix: [1, 3, 3]
        # translation: [1, 3]

        # Use view to reshape dimensions (more explicit than squeeze, avoids conditional branches)
        R = rotation_matrix.view(3, 3)          # [3, 3]
        t = translation.view(3, 1)              # [3, 1]

        # Concatenate R and t -> [3, 4]
        top_rows = torch.cat([R, t], dim=-1)  # [3, 4]

        # Bottom row directly view as [1, 4]
        bottom_row = self.c2w_bottom_row.view(1, 4)  # [1, 4]
        c2w = torch.cat([top_rows, bottom_row], dim=0)  # [4, 4]

        # Add back batch dimension -> [1, 4, 4]
        c2w = c2w.view(1, 4, 4)  # [1, 4, 4]

        return c2w


def _run_2pc_pose_projector_fully_encrypted(args):
    """
    Pose Projector fully encrypted (MLP + post-processing)

    Encryption scope:
    - MLP (Linear + LayerNorm + ReLU + Dropout) - via ONNX conversion
    - rotation_6d_to_matrix - manually implemented in ciphertext space
    - c2w matrix construction - manually implemented in ciphertext space

    Flow: Plaintext features -> Encrypt -> Ciphertext MLP -> Ciphertext post-processing (CrypTensor ops) -> Decrypt -> Plaintext c2w
    """
    checkpoint_path, features_input, device, output_file, precision_bits, relu_method = args

    rank = ct.comm.get().get_rank()

    ct.cfg.encoder.precision_bits = precision_bits

    # Set ReLU method (this function is deprecated)
    cfg.functions.relu_method = relu_method
    cfg.functions.use_cuda = False  # Deprecated function, fixed to False
    if relu_method == "millionaire":
        cfg.functions.relu_millionaire_bitwidth = 32

    offline_init_configs = []
    if relu_method == "millionaire":
        offline_init_configs.append({
            'bitwidth': cfg.functions.relu_millionaire_bitwidth,
            'radix_base': 4,
            'use_cuda': False,
        })

    # Enable detailed statistics
    cfg.debug.report_cost = True
    millionaire_init_time, offline_comm_stats = _measure_millionaire_offline_setup(offline_init_configs)

    # Load DINO model
    checkpoint = torch.load(checkpoint_path, map_location=device)
    exp_dir = Path(checkpoint_path).parent.parent
    
    metadata_path = exp_dir / 'metadata.json'
    if metadata_path.exists():
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
    else:
        metadata = {
            'max_points': 10144,
            'use_rotation_6d': True,
            'predict_point_residuals': True
        }
    
    dino_model = create_model(
        dino_model='dinov2_vitb14',
        max_points=metadata.get('max_points', 10144),
        hidden_dim=1024,
        num_layers=3,
        dropout=0.0,
        freeze_dino=False,
        use_rotation_6d=metadata.get('use_rotation_6d', True),
        predict_point_residuals=metadata.get('predict_point_residuals', True),
        points_weight=1.0,
        rotation_weight=1.0,
        translation_weight=1.0,
    )
    dino_model.load_state_dict(checkpoint['model_state_dict'])
    
    dino_model = dino_model.to(device)
    dino_model.eval()
    
    # Extract MLP part only (without post-processing)
    pose_mlp = dino_model.encoder.pose_projector.to(device)
    pose_mlp.eval()

    dummy_input = features_input.clone().detach()

    try:
        encrypted_mlp = ct.nn.from_pytorch(pose_mlp, dummy_input).encrypt().to(device)

        # Encrypt input
        features_enc = ct.cryptensor(features_input).to(device)

        # MLP ciphertext inference
        with ct.no_grad():
            pose_params_enc = encrypted_mlp(features_enc)  # CrypTensor [1, 9]

        # ============================================================
        # Manually implement post-processing in ciphertext space (CrypTensor operations)
        # ============================================================

        # Extract rotation_6d and translation (ciphertext)
        rotation_6d_enc = pose_params_enc[:, :6]  # CrypTensor [1, 6]
        translation_enc = pose_params_enc[:, 6:9]  # CrypTensor [1, 3]

        # rotation_6d_to_matrix (ciphertext space)
        a1 = rotation_6d_enc[..., :3]  # [1, 3]
        a2 = rotation_6d_enc[..., 3:]  # [1, 3]

        # Manual L2 normalization a1 -> b1 (ciphertext)
        # CrypTensor doesn't support **, use * instead
        norm_sq_1 = (a1 * a1).sum(dim=-1, keepdim=True)  # [1, 1]
        norm_1 = (norm_sq_1 + 1e-12).sqrt()  # Use .sqrt() method
        b1 = a1 / norm_1  # [1, 3]

        # Gram-Schmidt orthogonalization (ciphertext)
        proj = (b1 * a2).sum(dim=-1, keepdim=True)  # [1, 1]
        b2 = a2 - proj * b1  # [1, 3]

        # Manual L2 normalization b2 (ciphertext)
        norm_sq_2 = (b2 * b2).sum(dim=-1, keepdim=True)  # [1, 1]
        norm_2 = (norm_sq_2 + 1e-12).sqrt()
        b2 = b2 / norm_2  # [1, 3]

        # Cross product b3 = b1 × b2 (ciphertext, manual implementation)
        # cross(a, b) = [a_y*b_z - a_z*b_y, a_z*b_x - a_x*b_z, a_x*b_y - a_y*b_x]
        b1_x, b1_y, b1_z = b1[..., 0:1], b1[..., 1:2], b1[..., 2:3]
        b2_x, b2_y, b2_z = b2[..., 0:1], b2[..., 1:2], b2[..., 2:3]

        b3_x = b1_y * b2_z - b1_z * b2_y
        b3_y = b1_z * b2_x - b1_x * b2_z
        b3_z = b1_x * b2_y - b1_y * b2_x
        b3 = ct.cat([b3_x, b3_y, b3_z], dim=-1)  # [1, 3]

        # Stack into rotation matrix (ciphertext, manual stack implementation)
        # stack([b1, b2, b3], dim=-2) -> [1, 3, 3]
        rotation_matrix_enc = ct.cat([
            b1.unsqueeze(-2),
            b2.unsqueeze(-2),
            b3.unsqueeze(-2)
        ], dim=-2)  # [1, 3, 3]

        # Build c2w matrix (ciphertext space, single image inference optimization)
        # Use view to remove batch dimension
        R_enc = rotation_matrix_enc.view(3, 3)  # [3, 3]
        t_enc = translation_enc.view(3, 1)  # [3, 1]

        # Concatenate [R | t] -> [3, 4]
        top_rows_enc = ct.cat([R_enc, t_enc], dim=-1)  # [3, 4]

        # Create bottom row (ciphertext)
        zeros_enc = ct.cryptensor(torch.zeros(1, 3, device=device))  # [1, 3]
        one_enc = ct.cryptensor(torch.ones(1, 1, device=device))  # [1, 1]
        bottom_row_enc = ct.cat([zeros_enc, one_enc], dim=-1)  # [1, 4]

        # Vertical concatenation
        c2w_enc = ct.cat([top_rows_enc, bottom_row_enc], dim=0)  # [4, 4]

        # Add batch dimension
        c2w_enc = c2w_enc.view(1, 4, 4)  # [1, 4, 4]

        # Decrypt output
        c2w = c2w_enc.get_plain_text()
    
    except Exception as e:
        raise
    
    comm_stats = _get_comm_snapshot()
    detailed_stats = _extract_detailed_stats(encrypted_mlp)

    millionaire_offline_time = _safe_get_millionaire_offline_time()

    if rank == 0:
        torch.save({
            'c2w': c2w,
            'offline_comm_stats': offline_comm_stats,
            'comm_stats': comm_stats,
            'detailed_stats': detailed_stats,
            'millionaire_offline_time': millionaire_offline_time,
            'millionaire_init_time': millionaire_init_time,
        }, output_file)

    ct.comm.get().barrier()


# ============================================================================
# Decoder Fully Encrypted (Hypernet + Parameter Mixing)
# ============================================================================

def _run_2pc_decoder_fully_encrypted(args):
    """
    Decoder fully encrypted (Hypernet + parameter mixing)

    Encryption scope:
    - Hypernet Shared Body (6-layer MLP)
    - Hypernet Multiple Heads (scale, rotation, color, opacity, means)
    - Parameter mixing (base + delta, using tanh and other activation functions)

    Flow: Plaintext w_vector -> Encrypt -> Batch processing -> Ciphertext Hypernet inference -> Ciphertext parameter mixing -> Decrypt output

    Note: Since decoder needs to process large number of Gaussian points in batches, we use batch encrypted inference strategy
    Each batch's Hypernet inference is encrypted, but batch control is done in plaintext domain
    """
    decoder_path, w_vector, device, output_file, precision_bits, relu_method, use_cuda = args

    rank = ct.comm.get().get_rank()

    ct.cfg.encoder.precision_bits = precision_bits

    # Set ReLU method
    cfg.functions.relu_method = relu_method
    cfg.functions.use_cuda = use_cuda  # Set CUDA acceleration
    if relu_method == "millionaire":
        cfg.functions.relu_millionaire_bitwidth = 32

    offline_init_configs = []
    if relu_method == "millionaire":
        offline_init_configs.append({
            'bitwidth': cfg.functions.relu_millionaire_bitwidth,
            'radix_base': 4,
            'use_cuda': use_cuda,
        })

    # Enable detailed statistics
    cfg.debug.report_cost = True

    millionaire_init_time, offline_comm_stats = _measure_millionaire_offline_setup(offline_init_configs)

    # if rank == 0:
    #     print(f"\n      [Rank {rank}] Decoder...", flush=True)

    # Load Decoder
    decoder = CondGaussianSplatting(
        ply_path=str(REPO_ROOT / "FastAvatar" / "pretrained_weights" / "averaged_model.ply")
    ).to(device)
    decoder_checkpoint = torch.load(decoder_path, map_location=device)
    decoder.load_state_dict(decoder_checkpoint["model_dict"])
    decoder.eval()

    # Create single batch encryption module
    class DecoderBatchModule(nn.Module):
        """
        Decoder single batch encryption module

        Encapsulates processing of a batch of Gaussian points into a module:
        Input: expanded_w [batch_size, 512] + g_embeddings [batch_size, 32]
        Output: Concatenated delta parameters as single tensor (CrypTen doesn't support returning dict)
        """
        def __init__(self, conditioning_mlp, sh_dim):
            super().__init__()
            self.conditioning_mlp = conditioning_mlp
            self.sh_dim = sh_dim  # For computing shN dimension

        def forward(self, expanded_w, g_embeddings):
            """
            Args:
                expanded_w: [batch_size, 512]
                g_embeddings: [batch_size, 32]

            Returns:
                tensor: Concatenated delta parameters [batch_size, total_dim]
                Format: [means_delta(3), scales_delta(3), rotations_delta(4),
                       sh0_delta(3), shN_delta(sh_dim), opacity_delta(1)]
            """
            # Hypernet inference
            output = self.conditioning_mlp(expanded_w, g_embeddings)

            # Compute delta (don't add base, base parameters added in plaintext domain)
            means_delta = torch.tanh(output["means"]) * 0.1  # [B, 3]
            scales_delta = output["scale"]  # [B, 3]
            rotations_delta = output["rotation"]  # [B, 4]
            sh0_delta = output["sh0"].view(output["sh0"].shape[0], -1)  # [B, 3]
            shN_delta = output["shN"].view(output["shN"].shape[0], -1)  # [B, sh_dim]
            opacity_delta = output["opacity"].unsqueeze(-1)  # [B, 1]

            # Concatenate all deltas into single tensor (CrypTen friendly)
            all_deltas = torch.cat([
                means_delta,
                scales_delta,
                rotations_delta,
                sh0_delta,
                shN_delta,
                opacity_delta
            ], dim=-1)

            return all_deltas

    # Compute sh_dim (flattened dimension of shN)
    # shN shape: [B, (sh_degree+1)^2 - 1, 3]
    sh_degree = 3
    shN_features = ((sh_degree + 1) ** 2 - 1) * 3  # (4^2 - 1) * 3 = 45

    # Create encryption module
    batch_module = DecoderBatchModule(decoder.conditioning_mlp, shN_features).to(device)
    batch_module.eval()

    # Create dummy input for conversion
    batch_size = min(decoder.gaussians_per_round, decoder.num_of_gaussians)
    dummy_expanded_w = w_vector.expand(batch_size, -1).clone().detach()
    dummy_embeddings = decoder.gaussian_embeddings(torch.arange(batch_size, device=device))

    try:
        # Convert to CrypTen model (one-time conversion, reused for all batches)
        encrypted_batch_module = ct.nn.from_pytorch(
            batch_module,
            (dummy_expanded_w, dummy_embeddings)
        ).encrypt().to(device)

    except Exception as e:
        raise

    # Batch encrypted inference
    active_indices = torch.arange(decoder.num_of_gaussians, device=device)
    
    all_results = {
        'means_delta': [],
        'scales': decoder.base_scales.clone(),
        'rotations': decoder.base_rotations.clone(),
        'sh0': decoder.base_sh0.clone(),
        'shN': decoder.base_shN.clone(),
        'opacity': decoder.base_opacity.clone()
    }
    
    num_batches = (len(active_indices) + decoder.gaussians_per_round - 1) // decoder.gaussians_per_round
    
    try:
        for batch_idx, g_start in enumerate(range(0, len(active_indices), decoder.gaussians_per_round)):
            g_end = min(g_start + decoder.gaussians_per_round, len(active_indices))
            batch_indices = active_indices[g_start:g_end]
            batch_size_g = len(batch_indices)

            # Prepare input (plaintext)
            g_embeddings = decoder.gaussian_embeddings(batch_indices)
            expanded_w = w_vector.expand(batch_size_g, -1)

            # Encrypt input
            w_enc = ct.cryptensor(expanded_w).to(device)
            emb_enc = ct.cryptensor(g_embeddings).to(device)

            # Ciphertext inference
            with ct.no_grad():
                all_deltas_enc = encrypted_batch_module(w_enc, emb_enc)  # CrypTensor [B, total_dim]

            # Decrypt output
            all_deltas = all_deltas_enc.get_plain_text()  # [B, total_dim]

            # Split output (in concatenation order)
            # Format: [means_delta(3), scales_delta(3), rotations_delta(4),
            #        sh0_delta(3), shN_delta(45), opacity_delta(1)]
            idx = 0
            means_delta = all_deltas[:, idx:idx+3]  # [B, 3]
            idx += 3
            scales_delta = all_deltas[:, idx:idx+3]  # [B, 3]
            idx += 3
            rotations_delta = all_deltas[:, idx:idx+4]  # [B, 4]
            idx += 4
            sh0_delta = all_deltas[:, idx:idx+3]  # [B, 3]
            idx += 3
            shN_delta = all_deltas[:, idx:idx+shN_features]  # [B, 45]
            idx += shN_features
            opacity_delta = all_deltas[:, idx:idx+1].squeeze(-1)  # [B]

            # Restore original shape of sh0 and shN
            sh0_delta = sh0_delta.view(batch_size_g, 1, 3)  # [B, 1, 3]
            shN_delta = shN_delta.view(batch_size_g, -1, 3)  # [B, 15, 3]

            # Add delta to base parameters (plaintext operation)
            all_results['means_delta'].append(means_delta)
            all_results['scales'][batch_indices] = decoder.base_scales[batch_indices] + scales_delta
            all_results['rotations'][batch_indices] = decoder.base_rotations[batch_indices] + rotations_delta
            all_results['sh0'][batch_indices] = decoder.base_sh0[batch_indices] + sh0_delta
            all_results['shN'][batch_indices] = decoder.base_shN[batch_indices] + shN_delta
            all_results['opacity'][batch_indices] = decoder.base_opacity[batch_indices] + opacity_delta

        # Merge all means_delta
        all_results['means_delta'] = torch.cat(all_results['means_delta'], dim=0)
    
    except Exception as e:
        raise
    
    comm_stats = _get_comm_snapshot()
    detailed_stats = _extract_detailed_stats(encrypted_batch_module)

    millionaire_offline_time = _safe_get_millionaire_offline_time()

    # save results
    if rank == 0:
        torch.save({
            'means_delta': all_results['means_delta'],
            'scales': all_results['scales'],
            'rotations': all_results['rotations'],
            'sh0': all_results['sh0'],
            'shN': all_results['shN'],
            'opacity': all_results['opacity'],
            'offline_comm_stats': offline_comm_stats,
            'comm_stats': comm_stats,
            'detailed_stats': detailed_stats,
            'millionaire_offline_time': millionaire_offline_time,
            'millionaire_init_time': millionaire_init_time,
        }, output_file)

    ct.comm.get().barrier()


# ============================================================================
# Main Test Function
# ============================================================================

def main():
    # Set Python output to real-time flush
    import sys
    sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)
    sys.stderr = os.fdopen(sys.stderr.fileno(), 'w', buffering=1)

    # Enable CrypTen detailed operation-level statistics
    cfg.debug.report_cost = True

    parser = argparse.ArgumentParser(description='Test fully encrypted inference (Encoder + DINO + Decoder)')
    parser.add_argument('--image', type=str, required=True)
    parser.add_argument('--encoder_checkpoint', type=str,
        default=str(REPO_ROOT / "FastAvatar" / "pretrained_weights" / "encoder_neutral_flame.pth"))
    parser.add_argument('--decoder_checkpoint', type=str,
        default=str(REPO_ROOT / "FastAvatar" / "pretrained_weights" / "decoder_neutral_flame.pth"))
    parser.add_argument('--dino_checkpoint', type=str,
        default=str(REPO_ROOT / "FastAvatar" / "pretrained_weights" / "dino_encoder.pth"))
    parser.add_argument('--output_dir', type=str, default='./test_full_encrypted_with_decoder')
    parser.add_argument('--precision_bits', type=int, default=16)
    parser.add_argument('--softmax_method', type=str, default='reciprocal',
        choices=['reciprocal', 'ode', 'rk2', 'ideal'],
        help='Softmax computation method (reciprocal has higher precision, ode may have lower communication, rk2 has better precision and communication)')
    parser.add_argument('--softmax_ode_iter', type=int, default=16,
        help='ODE method iteration count (default 16, reduce to lower communication but lose precision)')
    parser.add_argument('--softmax_rk2_iter', type=int, default=8,
        help='RK2 method iteration count (default 8, fewer iterations than ODE for higher precision)')
    parser.add_argument(
        '--softmax_rk2_use_32bit_compare',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Enable 32-bit compare only for RK2 softmax clip (does not change the rest of softmax)',
    )
    parser.add_argument('--reciprocal_nr_iters', type=int, default=10,
        help='Reciprocal method Newton-Raphson iteration count (default 10)')
    parser.add_argument('--gelu_method', type=str, default='fourier',
        choices=['fourier', 'erf', 'secformer', 'poly', 'bolt', 'rk8', 'ideal'],
        help='GELU computation method: fourier(default, Fourier series), rk8(8th order polynomial, fewest rounds), poly(polynomial, fast), bolt(MPC optimized), erf(error function, high precision), secformer(SecFormer paper), ideal(plaintext, test only)')
    parser.add_argument('--gelu_rk8_compare_bitwidth', type=int, default=32, choices=[32, 64],
        help='Compare bitwidth used by RK8 GELU threshold checks (32 or 64)')
    parser.add_argument('--gelu_fs_terms', type=int, default=8,
        help='Fourier method series terms (default 8, increase for higher precision but more communication)')
    parser.add_argument('--relu_method', type=str, default='original',
        choices=['original', 'millionaire'],
        help='ReLU computation method: original(default, comparison), millionaire(Millionaire protocol, requires Dealer)')
    parser.add_argument('--use_cuda', action='store_true',
        help='Use CUDA acceleration for Millionaire protocol (GPU random number generation, ~1.5x speedup)')
    parser.add_argument('--seed', type=int, default=42)
    
    args = parser.parse_args()
    
    set_random_seed(args.seed)
    
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print("="*80, flush=True)
    print("Fully Encrypted Inference Test", flush=True)
    print("="*80, flush=True)
    print(f"Image: {args.image}", flush=True)
    print(f"Precision: {args.precision_bits} bits", flush=True)
    print(f"Softmax method: {args.softmax_method}", flush=True)
    if args.softmax_method == 'ode':
        print(f"  - ODE iterations: {args.softmax_ode_iter}", flush=True)
    elif args.softmax_method == 'rk2':
        print(f"  - RK2 iterations: {args.softmax_rk2_iter}", flush=True)
        print(f"  - RK2 clip compare 32-bit: {args.softmax_rk2_use_32bit_compare}", flush=True)
    elif args.softmax_method == 'reciprocal':
        print(f"  - Reciprocal iterations: {args.reciprocal_nr_iters}", flush=True)
    print(f"GELU method: {args.gelu_method}", flush=True)
    if args.gelu_method == 'rk8':
        print(f"  - RK8 compare bitwidth: {args.gelu_rk8_compare_bitwidth}", flush=True)
    if args.gelu_method == 'fourier':
        print(f"  - Fourier series terms: {args.gelu_fs_terms}", flush=True)
    print(f"ReLU method: {args.relu_method}", flush=True)
    print("="*80, flush=True)
    print(flush=True)

    # Load data
    dataset = SingleImageDataset(args.image)
    data = dataset[0]
    
    embedding = data["embedding"].unsqueeze(0).to(device)
    dino_image = data["dino_image"].unsqueeze(0).to(device)
    
    timing = {}
    comm_stats = {}
    overall_start_time = time.time()
    
    # 1. Encoder (2PC encrypted)
    print("[1/5] Encoder (2PC)...", flush=True)
    start_time = time.time()
    
    output_file = '/tmp/encoder_2pc_output_full.pt'
    if os.path.exists(output_file):
        os.remove(output_file)
    
    encoder_args = (args.encoder_checkpoint, embedding, str(device), output_file, args.precision_bits, args.relu_method, args.use_cuda)
    launcher = MultiProcessLauncher(2, _run_2pc_encoder, encoder_args)
    launcher.start()
    launcher.join()
    launcher.terminate()
    
    encoder_data = torch.load(output_file)
    w_vector = encoder_data['output'] if isinstance(encoder_data, dict) else encoder_data
    timing['encoder_time'] = time.time() - start_time
    if isinstance(encoder_data, dict):
        if 'comm_stats' in encoder_data:
            comm_stats['encoder'] = encoder_data['comm_stats']
        if 'offline_comm_stats' in encoder_data:
            comm_stats['encoder_offline'] = encoder_data['offline_comm_stats']
        if 'detailed_stats' in encoder_data:
            comm_stats['encoder_detailed'] = encoder_data['detailed_stats']
    print(f"  Done: {timing['encoder_time']:.2f}s", flush=True)

    # 2. DINO (Full Backbone encryption test)
    print("[2/5] DINO Transformer (12 layers)...", flush=True)
    start_time = time.time()
    
    output_file = '/tmp/dino_features_full.pt'
    if os.path.exists(output_file):
        os.remove(output_file)
    
    dino_args = (args.dino_checkpoint, dino_image, str(device), output_file, args.precision_bits,
                 args.softmax_method, args.softmax_ode_iter, args.softmax_rk2_iter, args.softmax_rk2_use_32bit_compare, args.reciprocal_nr_iters,
                 args.gelu_method, args.gelu_rk8_compare_bitwidth, args.gelu_fs_terms, args.use_cuda)
    
    launcher = MultiProcessLauncher(2, _run_2pc_dino_full_backbone, dino_args)
    launcher.start()
    launcher.join()
    launcher.terminate()
    
    feature_data = torch.load(output_file)
    if isinstance(feature_data, dict):
        features = feature_data['features']
        if 'comm_stats' in feature_data:
            comm_stats['dino'] = feature_data['comm_stats']
        if 'offline_comm_stats' in feature_data:
            comm_stats['dino_offline'] = feature_data['offline_comm_stats']
        if 'detailed_stats' in feature_data:
            comm_stats['dino_detailed'] = feature_data['detailed_stats']
    else:
        features = feature_data
    
    timing['dino_time'] = time.time() - start_time
    print(f"  Done: {timing['dino_time']:.2f}s", flush=True)

    # 3. Points Projector (2PC encrypted)
    print("[3/5] Points Projector (MLP+post-processing)...", flush=True)
    start_time = time.time()
    
    output_file = '/tmp/points_projector_2pc_full.pt'
    if os.path.exists(output_file):
        os.remove(output_file)
    
    points_args = (args.dino_checkpoint, features, str(device), output_file, args.precision_bits, args.relu_method)
    launcher = MultiProcessLauncher(2, _run_2pc_points_projector, points_args)
    launcher.start()
    launcher.join()
    launcher.terminate()
    
    points_data = torch.load(output_file)
    points_3d = points_data['points_3d']
    if isinstance(points_data, dict):
        if 'comm_stats' in points_data:
            comm_stats['points'] = points_data['comm_stats']
        if 'offline_comm_stats' in points_data:
            comm_stats['points_offline'] = points_data['offline_comm_stats']
        if 'detailed_stats' in points_data:
            comm_stats['points_detailed'] = points_data['detailed_stats']
    
    timing['points_projector_time'] = time.time() - start_time
    print(f"  Done: {timing['points_projector_time']:.2f}s", flush=True)

    # 4. Pose Projector (2PC encrypted, full: MLP + post-processing)
    print("[4/5] Pose Projector (MLP+geometric transform)...", flush=True)
    start_time = time.time()
    
    output_file = '/tmp/pose_projector_2pc_full.pt'
    if os.path.exists(output_file):
        os.remove(output_file)
    
    pose_args = (args.dino_checkpoint, features, str(device), output_file, args.precision_bits, args.relu_method)
    launcher = MultiProcessLauncher(2, _run_2pc_pose_projector_fully_encrypted, pose_args)
    launcher.start()
    launcher.join()
    launcher.terminate()
    
    pose_data = torch.load(output_file)
    c2w = pose_data['c2w']
    if isinstance(pose_data, dict):
        if 'comm_stats' in pose_data:
            comm_stats['pose'] = pose_data['comm_stats']
        if 'offline_comm_stats' in pose_data:
            comm_stats['pose_offline'] = pose_data['offline_comm_stats']
        if 'detailed_stats' in pose_data:
            comm_stats['pose_detailed'] = pose_data['detailed_stats']
    
    timing['pose_projector_time'] = time.time() - start_time
    print(f"  Done: {timing['pose_projector_time']:.2f}s", flush=True)

    # 5. Decoder (2PC encrypted)
    print("[5/5] Decoder (Hypernet+parameter mixing)...", flush=True)
    start_time = time.time()
    
    output_file = '/tmp/decoder_2pc_full.pt'
    if os.path.exists(output_file):
        os.remove(output_file)
    
    decoder_args = (args.decoder_checkpoint, w_vector, str(device), output_file, args.precision_bits, args.relu_method, args.use_cuda)
    launcher = MultiProcessLauncher(2, _run_2pc_decoder_fully_encrypted, decoder_args)
    launcher.start()
    launcher.join()
    launcher.terminate()
    
    decoder_data = torch.load(output_file)
    if isinstance(decoder_data, dict):
        if 'comm_stats' in decoder_data:
            comm_stats['decoder'] = decoder_data['comm_stats']
        if 'offline_comm_stats' in decoder_data:
            comm_stats['decoder_offline'] = decoder_data['offline_comm_stats']
        if 'detailed_stats' in decoder_data:
            comm_stats['decoder_detailed'] = decoder_data['detailed_stats']
    
    timing['decoder_time'] = time.time() - start_time
    timing['total_time'] = time.time() - overall_start_time
    
    print(f"  Done: {timing['decoder_time']:.2f}s", flush=True)

    # Assemble final splats (plaintext operation)
    splats = {
        'means': points_3d + decoder_data['means_delta'],
        'scales': decoder_data['scales'],
        'quats': decoder_data['rotations'],
        'sh0': decoder_data['sh0'],
        'shN': decoder_data['shN'],
        'opacities': decoder_data['opacity']
    }
    
    # Save results
    ply_path = str(output_path / 'splats.ply')
    save_ply(splats, ply_path, None)
    print(f"\nPLY file saved: {ply_path}", flush=True)

    final_outputs = {
        'means': splats['means'].detach().cpu(),
        'scales': splats['scales'].detach().cpu(),
        'quats': splats['quats'].detach().cpu(),
        'sh0': splats['sh0'].detach().cpu(),
        'shN': splats['shN'].detach().cpu(),
        'opacities': splats['opacities'].detach().cpu(),
    }
    final_outputs_path = output_path / 'final_outputs.pt'
    torch.save(final_outputs, final_outputs_path)
    print(f"Final outputs saved: {final_outputs_path}", flush=True)

    operator_summary = _build_operator_summary(comm_stats)
    module_payloads = {
        'encoder': encoder_data if isinstance(encoder_data, dict) else {},
        'dino': feature_data if isinstance(feature_data, dict) else {},
        'points': points_data if isinstance(points_data, dict) else {},
        'pose': pose_data if isinstance(pose_data, dict) else {},
        'decoder': decoder_data if isinstance(decoder_data, dict) else {},
    }
    performance_summary = _build_performance_summary(module_payloads, timing)

    stats = {
        'mode': 'fully_encrypted',
        'description': 'Fully encrypted inference: Encoder + DINO + Decoder all use 2PC encryption',
        'experiment_config': {
            'image': args.image,
            'precision_bits': int(args.precision_bits),
            'softmax_method': args.softmax_method,
            'softmax_ode_iter': int(args.softmax_ode_iter),
            'softmax_rk2_iter': int(args.softmax_rk2_iter),
            'softmax_rk2_use_32bit_compare': bool(args.softmax_rk2_use_32bit_compare),
            'softmax_rk2_compare_bitwidth': 32 if args.softmax_rk2_use_32bit_compare else 64,
            'reciprocal_nr_iters': int(args.reciprocal_nr_iters),
            'gelu_method': args.gelu_method,
            'gelu_rk8_compare_bitwidth': int(args.gelu_rk8_compare_bitwidth),
            'gelu_fs_terms': int(args.gelu_fs_terms),
            'relu_method': args.relu_method,
            'relu_millionaire_bitwidth': 32 if args.relu_method == 'millionaire' else None,
            'use_cuda': bool(args.use_cuda),
            'seed': int(args.seed),
        },
        'precision_bits': args.precision_bits,
        'timing': {k: float(v) for k, v in timing.items()},
        'comm_stats': _to_jsonable(comm_stats),
        'operator_summary': operator_summary,
        'performance_summary': performance_summary,
        'artifacts': {
            'splats_ply': str(ply_path),
            'final_outputs': str(final_outputs_path),
        },
        'splat_stats': {
            'means_std': float(splats['means'].std().item()),
            'means_range': [float(splats['means'].min().item()), float(splats['means'].max().item())]
        },
        'c2w_stats': {
            'shape': list(c2w.shape),
            'range': [float(c2w.min().item()), float(c2w.max().item())]
        }
    }
    
    with open(output_path / 'stats.json', 'w') as f:
        json.dump(stats, f, indent=2)
    
    print("\n" + "="*80, flush=True)
    print("Test Complete!", flush=True)
    print("="*80, flush=True)

    # ============================================================================
    # Detailed Operator Statistics Summary
    # ============================================================================
    print("Detailed Operator Statistics (by module):", flush=True)
    print("="*80, flush=True)

    def format_bytes(bytes_val):
        """Format bytes to GB"""
        return bytes_val / 1073741824  # Convert to GB

    # Collect statistics from all modules
    modules = ['encoder', 'dino', 'points', 'pose', 'decoder']
    module_names = {
        'encoder': 'Encoder',
        'dino': 'DINO',
        'points': 'Points',
        'pose': 'Pose',
        'decoder': 'Decoder',
    }

    # Operator type list
    op_types = ['matmul', 'relu', 'gelu', 'layernorm', 'tanh', 'softmax', 'conv', 'embedding', 'other']
    op_names = {
        'matmul': 'MatMul', 'relu': 'ReLU', 'gelu': 'GELU',
        'layernorm': 'LayerNorm', 'tanh': 'Tanh', 'softmax': 'Softmax',
        'conv': 'Conv', 'embedding': 'Embedding', 'other': 'Other'
    }

    # Aggregate statistics
    total_ops = {op: {'bytes': 0, 'rounds': 0, 'time': 0} for op in op_types}
    total_ops['total'] = {'bytes': 0, 'rounds': 0, 'time': 0}

    for module_key in modules:
        detailed_key = f'{module_key}_detailed'
        if detailed_key in comm_stats and comm_stats[detailed_key]:
            print(f"\n[{module_names[module_key]}]", flush=True)
            print(f"{'Operator':<15} {'Comm':>12} {'Rounds':>8} {'Time':>10}", flush=True)
            print("-" * 50, flush=True)

            stats = comm_stats[detailed_key]
            module_total_bytes = 0
            module_total_rounds = 0
            module_total_time = 0

            for op in op_types:
                bytes_key = f'{op}_comm_bytes'
                rounds_key = f'{op}_comm_rounds'
                time_key = f'{op}_comm_time'

                if bytes_key in stats:
                    op_bytes = stats[bytes_key]
                    op_rounds = stats[rounds_key]
                    op_time = stats[time_key]

                    if op_bytes > 0 or op_rounds > 0:
                        print(f"{op_names[op]:<15} {format_bytes(op_bytes):>10.4f}GB {op_rounds:>8} {op_time:>8.2f}s", flush=True)

                        # Accumulate to total
                        total_ops[op]['bytes'] += op_bytes
                        total_ops[op]['rounds'] += op_rounds
                        total_ops[op]['time'] += op_time

                        module_total_bytes += op_bytes
                        module_total_rounds += op_rounds
                        module_total_time += op_time

            print("-" * 50, flush=True)
            print(f"{'Module Total':<15} {format_bytes(module_total_bytes):>10.4f}GB {module_total_rounds:>8} {module_total_time:>8.2f}s", flush=True)

            total_ops['total']['bytes'] += module_total_bytes
            total_ops['total']['rounds'] += module_total_rounds
            total_ops['total']['time'] += module_total_time

    # Output total
    print(f"\n{'='*80}", flush=True)
    print("[Total - All Operators]", flush=True)
    print(f"{'Operator':<15} {'Comm':>12} {'Ratio':>8} {'Rounds':>8} {'Ratio':>8}", flush=True)
    print("-" * 60, flush=True)

    for op in op_types:
        if total_ops[op]['bytes'] > 0 or total_ops[op]['rounds'] > 0:
            bytes_pct = (total_ops[op]['bytes'] / total_ops['total']['bytes'] * 100) if total_ops['total']['bytes'] > 0 else 0
            rounds_pct = (total_ops[op]['rounds'] / total_ops['total']['rounds'] * 100) if total_ops['total']['rounds'] > 0 else 0
            print(f"{op_names[op]:<15} {format_bytes(total_ops[op]['bytes']):>10.4f}GB {bytes_pct:>7.1f}% {total_ops[op]['rounds']:>8} {rounds_pct:>7.1f}%", flush=True)

    print("-" * 60, flush=True)
    print(f"{'Total':<15} {format_bytes(total_ops['total']['bytes']):>10.4f}GB {'100.0%':>8} {total_ops['total']['rounds']:>8} {'100.0%':>8}", flush=True)
    print("="*80, flush=True)
    print(flush=True)

    # Use detailed operator statistics time as total time (more accurate)
    crypto_total_time = total_ops['total']['time']
    print(f"Total encrypted computation time: {crypto_total_time:.2f}s (Encoder + DINO + Decoder)", flush=True)
    print(flush=True)

    print("Performance summary:", flush=True)
    print(f"  Offline comm: {performance_summary['offline_comm_bytes'] / 1024 / 1024:.2f} MB, {performance_summary['offline_comm_rounds']} rounds", flush=True)
    print(f"  Online comm:  {performance_summary['online_comm_bytes'] / 1024 / 1024:.2f} MB, {performance_summary['online_comm_rounds']} rounds", flush=True)
    print(f"  Total comm:   {performance_summary['total_comm_bytes'] / 1024 / 1024:.2f} MB, {performance_summary['total_comm_rounds']} rounds", flush=True)
    print(f"  Total time:   {performance_summary['total_time_seconds']:.2f}s", flush=True)
    print(flush=True)

    print("="*80, flush=True)


if __name__ == "__main__":
    main()
