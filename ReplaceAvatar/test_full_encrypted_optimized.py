"""
Optimized full encrypted inference (process fusion, warmup, and offline precomputation)
====================================

Optimizations:
1. Process fusion: merge Encoder with DINO, and Points Projector with Pose Projector.
2. Warmup: run a small CrypTen inference before the main inference.
3. Offline precomputation: precompute Millionaire materials.

Expected effects:
- reduce process startup overhead by about 5-6 seconds
- reduce Millionaire protocol initialization overhead
- improve overall inference efficiency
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


# ============================================================================
# 2PC Encoder module
# ============================================================================

class CrypTenEncoder(nn.Module):
    def __init__(self, target_dim=512):
        super().__init__()
        self.normalize = ct.nn.Normalize(p=2, dim=1, eps=1e-12)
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
        env["PYTHONUNBUFFERED"] = "1"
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


# ============================================================================
# Optimization 1: warmup function
# ============================================================================

def warmup_crypten(use_cuda=False, relu_method='original'):
    """
    CrypTen warmup function.
    - initialize the Millionaire protocol if needed
    - run a small encrypted inference to trigger JIT compilation and memory allocation
    """
    rank = ct.comm.get().get_rank()

    # 1. Initialize the Millionaire protocol once if needed
    if relu_method == "millionaire":
        from crypten.mpc.primitives.millionaire import ensure_dealer_relu_dynamic
        ensure_dealer_relu_dynamic(
            bitwidth=getattr(cfg.functions, "relu_millionaire_bitwidth", 32),
            radix_base=4,
            use_cuda=use_cuda,
        )
        if rank == 0:
            print("      [Warmup] Millionaire protocol initialized", flush=True)

    # 2. Small encrypted warmup run
    dummy_model = nn.Linear(64, 64)
    dummy_input = torch.randn(1, 64)
    encrypted_model = ct.nn.from_pytorch(dummy_model, dummy_input).encrypt()

    input_enc = ct.cryptensor(dummy_input)
    with ct.no_grad():
        _ = encrypted_model(input_enc)

    if rank == 0:
        print("      [Warmup] CrypTen warmup complete", flush=True)


# ============================================================================
# Optimization 2: process fusion - Encoder + DINO
# ============================================================================

def _run_2pc_encoder_and_dino(args):
    """
    merge Encoder and DINO into one process
    reduce process startup overhead and Millionaire protocol initialization overhead
    """
    (encoder_path, embedding, dino_checkpoint, dino_image, device,
     output_file_encoder, output_file_dino, precision_bits,
     softmax_method, ode_iters, rk2_iters, recip_iters,
     gelu_method, gelu_rk8_compare_bitwidth, gelu_fs_terms, relu_method, use_cuda, softmax_rk2_use_32bit_compare) = args

    rank = ct.comm.get().get_rank()

    # Configure CrypTen
    ct.cfg.encoder.precision_bits = precision_bits
    cfg.functions.relu_method = relu_method
    cfg.functions.use_cuda = use_cuda
    cfg.functions.softmax_method = softmax_method
    cfg.functions.softmax_ode_iter_num = ode_iters
    cfg.functions.softmax_rk2_iter_num = rk2_iters
    cfg.functions.softmax_rk2_use_32bit_compare = softmax_rk2_use_32bit_compare
    cfg.functions.reciprocal_nr_iters = recip_iters
    cfg.functions.gelu_method = gelu_method
    if gelu_method == 'rk8':
        cfg.functions.gelu_rk8_compare_bitwidth = gelu_rk8_compare_bitwidth
    if relu_method == "millionaire":
        cfg.functions.relu_millionaire_bitwidth = 32
    if gelu_method == 'fourier':
        cfg.functions.gelu_fs_terms = gelu_fs_terms
    cfg.debug.report_cost = True

    # ========== warmup (once) ==========
    if rank == 0:
        print("      [Rank 0] start warmup...", flush=True)
        if gelu_method == 'rk8':
            print(f"      [Rank 0] RK8 GELU compare bitwidth: {gelu_rk8_compare_bitwidth}", flush=True)
    warmup_crypten(use_cuda=use_cuda, relu_method=relu_method)

    # ========== stage1: Encoder ==========
    if rank == 0:
        print("      [Rank 0] start Encoder inference...", flush=True)

    ct.comm.get().reset_communication_stats()

    encoder_model = load_encoder_weights(encoder_path, device)
    dummy = torch.randn(1, 512).to(device)
    encrypted_encoder = ct.nn.from_pytorch(encoder_model, dummy).encrypt().to(device)

    input_enc = ct.cryptensor(embedding).to(device)
    with ct.no_grad():
        output_enc = encrypted_encoder(input_enc)
    w_vector = output_enc.get_plain_text()

    # Collect Encoder statistics
    encoder_comm_stats = ct.comm.get().get_communication_stats()

    # Collect Millionaire offline time
    millionaire_offline_time = 0.0
    if relu_method == "millionaire":
        from crypten.mpc.primitives.millionaire import get_millionaire_offline_time
        millionaire_offline_time = get_millionaire_offline_time()

    # Collect Encoder statistics
    def find_graph_stats(module):
        if hasattr(module, 'matmul_comm_bytes'):
            return {
                'matmul_comm_bytes': module.matmul_comm_bytes,
                'matmul_comm_rounds': module.matmul_comm_rounds,
                'matmul_comm_time': module.matmul_comm_time,
                'gelu_comm_bytes': module.gelu_comm_bytes,
                'gelu_comm_rounds': module.gelu_comm_rounds,
                'gelu_comm_time': module.gelu_comm_time,
                'layernorm_comm_bytes': module.layernorm_comm_bytes,
                'layernorm_comm_rounds': module.layernorm_comm_rounds,
                'layernorm_comm_time': module.layernorm_comm_time,
                'tanh_comm_bytes': module.tanh_comm_bytes,
                'tanh_comm_rounds': module.tanh_comm_rounds,
                'tanh_comm_time': module.tanh_comm_time,
                'relu_comm_bytes': module.relu_comm_bytes,
                'relu_comm_rounds': module.relu_comm_rounds,
                'relu_comm_time': module.relu_comm_time,
                'softmax_comm_bytes': module.softmax_comm_bytes,
                'softmax_comm_rounds': module.softmax_comm_rounds,
                'softmax_comm_time': module.softmax_comm_time,
                'conv_comm_bytes': module.conv_comm_bytes,
                'conv_comm_rounds': module.conv_comm_rounds,
                'conv_comm_time': module.conv_comm_time,
                'embedding_comm_bytes': module.embedding_comm_bytes,
                'embedding_comm_rounds': module.embedding_comm_rounds,
                'embedding_comm_time': module.embedding_comm_time,
                'other_comm_bytes': module.other_comm_bytes,
                'other_comm_rounds': module.other_comm_rounds,
                'other_comm_time': module.other_comm_time,
                'total_comm_bytes': module.total_comm_bytes,
                'total_comm_rounds': module.total_comm_rounds,
                'total_comm_time': module.total_comm_time,
            }
        for child in module.children():
            result = find_graph_stats(child)
            if result:
                return result
        return None

    encoder_detailed_stats = find_graph_stats(encrypted_encoder) or {}

    if rank == 0:
        torch.save({
            'output': w_vector,
            'comm_stats': encoder_comm_stats,
            'detailed_stats': encoder_detailed_stats,
            'millionaire_offline_time': millionaire_offline_time
        }, output_file_encoder)
        print("      [Rank 0] Encoder complete", flush=True)

    # ========== stage2: DINO ==========
    if rank == 0:
        print("      [Rank 0] start DINO inference...", flush=True)

    ct.comm.get().reset_communication_stats()

    # load DINO model
    checkpoint = torch.load(dino_checkpoint, map_location=device)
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

    # Embedding(plaintext)
    with torch.no_grad():
        x = dino_backbone.prepare_tokens_with_masks(dino_image, masks=None)

    # create Transformer module
    class TransformerBackbone(nn.Module):
        def __init__(self, blocks, norm):
            super().__init__()
            self.blocks = nn.Sequential(*blocks)
            self.norm = norm

        def forward(self, x):
            x = self.blocks(x)
            x = self.norm(x)
            return x[:, 0]

    transformer = TransformerBackbone(dino_backbone.blocks, dino_backbone.norm).to(device)
    transformer.eval()

    dummy_input = x.clone().detach()
    encrypted_transformer = ct.nn.from_pytorch(transformer, dummy_input).encrypt().to(device)

    x_enc = ct.cryptensor(x).to(device)
    with ct.no_grad():
        features_enc = encrypted_transformer(x_enc)
    features = features_enc.get_plain_text()

    # Collect DINO statistics
    dino_comm_stats = ct.comm.get().get_communication_stats()
    dino_detailed_stats = find_graph_stats(encrypted_transformer) or {}

    if rank == 0:
        torch.save({
            'features': features,
            'comm_stats': dino_comm_stats,
            'detailed_stats': dino_detailed_stats
        }, output_file_dino)
        print("      [Rank 0] DINO complete", flush=True)

    ct.comm.get().barrier()


# ============================================================================
# Decoder function with warmup optimization
# ============================================================================

def _run_2pc_decoder_optimized(args):
    """Fully encrypted Decoder with warmup optimization."""
    decoder_path, w_vector, device, output_file, precision_bits, relu_method, use_cuda = args

    rank = ct.comm.get().get_rank()

    ct.cfg.encoder.precision_bits = precision_bits
    cfg.functions.relu_method = relu_method
    cfg.functions.use_cuda = use_cuda
    cfg.debug.report_cost = True

    # Warm up if the Millionaire protocol is not initialized
    if relu_method == "millionaire":
        from crypten.mpc.primitives.millionaire import ensure_dealer_relu_dynamic
        ensure_dealer_relu_dynamic(
            bitwidth=getattr(cfg.functions, "relu_millionaire_bitwidth", 32),
            radix_base=4,
            use_cuda=use_cuda,
        )
        if rank == 0:
            print("      [Decoder] Millionaire protocol initialized", flush=True)

    ct.comm.get().reset_communication_stats()

    # load Decoder
    decoder = CondGaussianSplatting(
        ply_path=str(REPO_ROOT / "FastAvatar" / "pretrained_weights" / "averaged_model.ply")
    ).to(device)
    decoder_checkpoint = torch.load(decoder_path, map_location=device)
    decoder.load_state_dict(decoder_checkpoint["model_dict"])
    decoder.eval()

    # Create the single-batch encrypted module
    class DecoderBatchModule(nn.Module):
        def __init__(self, conditioning_mlp, sh_dim):
            super().__init__()
            self.conditioning_mlp = conditioning_mlp
            self.sh_dim = sh_dim

        def forward(self, expanded_w, g_embeddings):
            output = self.conditioning_mlp(expanded_w, g_embeddings)
            means_delta = torch.tanh(output["means"]) * 0.1
            scales_delta = output["scale"]
            rotations_delta = output["rotation"]
            sh0_delta = output["sh0"].view(output["sh0"].shape[0], -1)
            shN_delta = output["shN"].view(output["shN"].shape[0], -1)
            opacity_delta = output["opacity"].unsqueeze(-1)

            all_deltas = torch.cat([
                means_delta, scales_delta, rotations_delta,
                sh0_delta, shN_delta, opacity_delta
            ], dim=-1)
            return all_deltas

    sh_degree = 3
    shN_features = ((sh_degree + 1) ** 2 - 1) * 3

    batch_module = DecoderBatchModule(decoder.conditioning_mlp, shN_features).to(device)
    batch_module.eval()

    batch_size = min(decoder.gaussians_per_round, decoder.num_of_gaussians)
    dummy_expanded_w = w_vector.expand(batch_size, -1).clone().detach()
    dummy_embeddings = decoder.gaussian_embeddings(torch.arange(batch_size, device=device))

    encrypted_batch_module = ct.nn.from_pytorch(
        batch_module,
        (dummy_expanded_w, dummy_embeddings)
    ).encrypt().to(device)

    active_indices = torch.arange(decoder.num_of_gaussians, device=device)

    all_results = {
        'means_delta': [],
        'scales': decoder.base_scales.clone(),
        'rotations': decoder.base_rotations.clone(),
        'sh0': decoder.base_sh0.clone(),
        'shN': decoder.base_shN.clone(),
        'opacity': decoder.base_opacity.clone()
    }

    for batch_idx, g_start in enumerate(range(0, len(active_indices), decoder.gaussians_per_round)):
        g_end = min(g_start + decoder.gaussians_per_round, len(active_indices))
        batch_indices = active_indices[g_start:g_end]
        batch_size_g = len(batch_indices)

        g_embeddings = decoder.gaussian_embeddings(batch_indices)
        expanded_w = w_vector.expand(batch_size_g, -1)

        w_enc = ct.cryptensor(expanded_w).to(device)
        emb_enc = ct.cryptensor(g_embeddings).to(device)

        with ct.no_grad():
            all_deltas_enc = encrypted_batch_module(w_enc, emb_enc)

        all_deltas = all_deltas_enc.get_plain_text()

        idx = 0
        means_delta = all_deltas[:, idx:idx+3]; idx += 3
        scales_delta = all_deltas[:, idx:idx+3]; idx += 3
        rotations_delta = all_deltas[:, idx:idx+4]; idx += 4
        sh0_delta = all_deltas[:, idx:idx+3]; idx += 3
        shN_delta = all_deltas[:, idx:idx+shN_features]; idx += shN_features
        opacity_delta = all_deltas[:, idx:idx+1].squeeze(-1)

        sh0_delta = sh0_delta.view(batch_size_g, 1, 3)
        shN_delta = shN_delta.view(batch_size_g, -1, 3)

        all_results['means_delta'].append(means_delta)
        all_results['scales'][batch_indices] = decoder.base_scales[batch_indices] + scales_delta
        all_results['rotations'][batch_indices] = decoder.base_rotations[batch_indices] + rotations_delta
        all_results['sh0'][batch_indices] = decoder.base_sh0[batch_indices] + sh0_delta
        all_results['shN'][batch_indices] = decoder.base_shN[batch_indices] + shN_delta
        all_results['opacity'][batch_indices] = decoder.base_opacity[batch_indices] + opacity_delta

    all_results['means_delta'] = torch.cat(all_results['means_delta'], dim=0)

    comm_stats = ct.comm.get().get_communication_stats()

    def find_graph_stats(module):
        if hasattr(module, 'matmul_comm_bytes'):
            return {k: getattr(module, k) for k in [
                'matmul_comm_bytes', 'matmul_comm_rounds', 'matmul_comm_time',
                'relu_comm_bytes', 'relu_comm_rounds', 'relu_comm_time',
                'tanh_comm_bytes', 'tanh_comm_rounds', 'tanh_comm_time',
                'other_comm_bytes', 'other_comm_rounds', 'other_comm_time',
                'total_comm_bytes', 'total_comm_rounds', 'total_comm_time'
            ] if hasattr(module, k)}
        for child in module.children():
            result = find_graph_stats(child)
            if result:
                return result
        return None

    detailed_stats = find_graph_stats(encrypted_batch_module) or {}

    millionaire_offline_time = 0.0
    if relu_method == "millionaire":
        from crypten.mpc.primitives.millionaire import get_millionaire_offline_time
        millionaire_offline_time = get_millionaire_offline_time()

    if rank == 0:
        torch.save({
            'means_delta': all_results['means_delta'],
            'scales': all_results['scales'],
            'rotations': all_results['rotations'],
            'sh0': all_results['sh0'],
            'shN': all_results['shN'],
            'opacity': all_results['opacity'],
            'comm_stats': comm_stats,
            'detailed_stats': detailed_stats,
            'millionaire_offline_time': millionaire_offline_time
        }, output_file)

    ct.comm.get().barrier()

class PosePostProcessingModule(nn.Module):
    """Pose postprocessing module, fully encrypted version."""
    def __init__(self):
        super().__init__()
        bottom_row = torch.tensor([[0., 0., 0., 1.]], dtype=torch.float32)
        self.register_buffer('c2w_bottom_row', bottom_row)
        self.eps = 1e-12

    def forward(self, pose_params):
        rotation_6d = pose_params[:, :6]
        translation = pose_params[:, 6:9]

        a1 = rotation_6d[..., :3]
        a2 = rotation_6d[..., 3:]

        norm_sq_1 = (a1 ** 2).sum(dim=-1, keepdim=True)
        norm_1 = torch.sqrt(norm_sq_1 + self.eps)
        b1 = a1 / norm_1

        proj = (b1 * a2).sum(dim=-1, keepdim=True)
        b2 = a2 - proj * b1

        norm_sq_2 = (b2 ** 2).sum(dim=-1, keepdim=True)
        norm_2 = torch.sqrt(norm_sq_2 + self.eps)
        b2 = b2 / norm_2

        b3 = torch.cross(b1, b2, dim=-1)
        rotation_matrix = torch.stack([b1, b2, b3], dim=-2)

        R = rotation_matrix.view(3, 3)
        t = translation.view(3, 1)
        top_rows = torch.cat([R, t], dim=-1)
        bottom_row = self.c2w_bottom_row.view(1, 4)
        c2w = torch.cat([top_rows, bottom_row], dim=0)
        c2w = c2w.view(1, 4, 4)

        return c2w


def _run_2pc_points_and_pose(args):
    """
    merge Points Projector and Pose Projector into one process
    reduce process startup overhead
    """
    (dino_checkpoint, features_input, device,
     output_file_points, output_file_pose, precision_bits, relu_method) = args

    rank = ct.comm.get().get_rank()

    ct.cfg.encoder.precision_bits = precision_bits
    cfg.functions.relu_method = relu_method
    cfg.functions.use_cuda = False
    cfg.debug.report_cost = True

    # Configure Millionaire ReLU
    if relu_method == "millionaire":
        from crypten.mpc.primitives.millionaire import ensure_dealer_relu_dynamic
        cfg.functions.relu_millionaire_bitwidth = 32
        ensure_dealer_relu_dynamic(
            bitwidth=cfg.functions.relu_millionaire_bitwidth,
            radix_base=4,
            use_cuda=False,
        )

    # load DINO model
    checkpoint = torch.load(dino_checkpoint, map_location=device)
    exp_dir = Path(dino_checkpoint).parent.parent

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
        print("      [Rank 0] DINO model loaded", flush=True)

    # ========== stage1: Points Projector ==========
    if rank == 0:
        print("      [Rank 0] start Points Projector...", flush=True)

    ct.comm.get().reset_communication_stats()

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
            points_flat = self.projector(x)
            points_output = points_flat.view(-1, self.max_points, 3)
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

    dummy_input = features_input.clone().detach()
    encrypted_points = ct.nn.from_pytorch(points_module, dummy_input).encrypt().to(device)

    features_enc = ct.cryptensor(features_input).to(device)
    with ct.no_grad():
        points_3d_enc = encrypted_points(features_enc)
    points_3d = points_3d_enc.get_plain_text()[0]

    if rank == 0:
        torch.save({'points_3d': points_3d}, output_file_points)
        print("      [Rank 0] Points Projector complete", flush=True)

    # ========== stage2: Pose Projector ==========
    if rank == 0:
        print("      [Rank 0] start Pose Projector...", flush=True)

    ct.comm.get().reset_communication_stats()

    # MLP component
    pose_mlp = dino_model.encoder.pose_projector
    pose_mlp = pose_mlp.to(device)
    pose_mlp.eval()

    encrypted_mlp = ct.nn.from_pytorch(pose_mlp, dummy_input).encrypt().to(device)

    features_enc = ct.cryptensor(features_input).to(device)
    with ct.no_grad():
        pose_params_enc = encrypted_mlp(features_enc)
    pose_params = pose_params_enc.get_plain_text()

    # Postprocessing is implemented manually because CrypTen does not support these stack/cat operations
    # Complete postprocessing in plaintext for non-private metadata
    rotation_6d = pose_params[:, :6]
    translation = pose_params[:, 6:9]

    # rotation_6d_to_matrix
    a1 = rotation_6d[..., :3]
    a2 = rotation_6d[..., 3:]

    # L2 normalization
    norm_1 = torch.sqrt((a1 ** 2).sum(dim=-1, keepdim=True) + 1e-12)
    b1 = a1 / norm_1

    # Gram-Schmidt orthogonalization
    proj = (b1 * a2).sum(dim=-1, keepdim=True)
    b2 = a2 - proj * b1
    norm_2 = torch.sqrt((b2 ** 2).sum(dim=-1, keepdim=True) + 1e-12)
    b2 = b2 / norm_2

    # Cross product
    b3 = torch.cross(b1, b2, dim=-1)
    rotation_matrix = torch.stack([b1, b2, b3], dim=-2)

    # Build c2w matrix
    R = rotation_matrix.view(3, 3)
    t = translation.view(3, 1)
    top_rows = torch.cat([R, t], dim=-1)
    bottom_row = torch.tensor([[0., 0., 0., 1.]], device=device)
    c2w = torch.cat([top_rows, bottom_row], dim=0).view(1, 4, 4)

    if rank == 0:
        torch.save({'c2w': c2w}, output_file_pose)
        print("      [Rank 0] Pose Projector complete", flush=True)

    ct.comm.get().barrier()


# ============================================================================
# Optimized main test function (3 processes instead of 5)
# ============================================================================

def main():
    """
    Optimized main routine

    Optimizations:
    1. Process fusion: 5 processes -> 3 processes
       - process 1: Encoder + DINO (shared warmup)
       - process 2: Points + Pose Projector (shared model loading)
       - process 3: Decoder
    2. Warmup: run a small CrypTen inference first
    3. Offline precomputation: precompute Millionaire materials
    """
    import sys
    sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)
    sys.stderr = os.fdopen(sys.stderr.fileno(), 'w', buffering=1)

    cfg.debug.report_cost = True

    parser = argparse.ArgumentParser(description='optimized full encrypted inference')
    parser.add_argument('--image', type=str, required=True)
    parser.add_argument('--encoder_checkpoint', type=str,
        default=str(REPO_ROOT / "FastAvatar" / "pretrained_weights" / "encoder_neutral_flame.pth"))
    parser.add_argument('--decoder_checkpoint', type=str,
        default=str(REPO_ROOT / "FastAvatar" / "pretrained_weights" / "decoder_neutral_flame.pth"))
    parser.add_argument('--dino_checkpoint', type=str,
        default=str(REPO_ROOT / "FastAvatar" / "pretrained_weights" / "dino_encoder.pth"))
    parser.add_argument('--output_dir', type=str, default='./test_optimized')
    parser.add_argument('--precision_bits', type=int, default=16)
    parser.add_argument('--softmax_method', type=str, default='rk2',
        choices=['reciprocal', 'ode', 'rk2', 'ideal'])
    parser.add_argument('--softmax_ode_iter', type=int, default=16)
    parser.add_argument('--softmax_rk2_iter', type=int, default=8)
    parser.add_argument(
        '--softmax_rk2_use_32bit_compare',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Enable 32-bit compare only for RK2 softmax clip (does not change the rest of softmax)',
    )
    parser.add_argument('--reciprocal_nr_iters', type=int, default=10)
    parser.add_argument('--gelu_method', type=str, default='rk8',
        choices=['fourier', 'erf', 'secformer', 'poly', 'bolt', 'rk8', 'ideal'])
    parser.add_argument('--gelu_rk8_compare_bitwidth', type=int, default=32, choices=[32, 64],
        help='Compare bitwidth used by RK8 GELU threshold comparisons (32 or 64)')
    parser.add_argument('--gelu_fs_terms', type=int, default=8)
    parser.add_argument('--relu_method', type=str, default='millionaire',
        choices=['original', 'millionaire'])
    parser.add_argument('--use_cuda', action='store_true', default=True)
    parser.add_argument('--seed', type=int, default=42)

    args = parser.parse_args()
    set_random_seed(args.seed)

    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print("="*80, flush=True)
    print("Optimized full encrypted inference test", flush=True)
    print("="*80, flush=True)
    print(f"image: {args.image}", flush=True)
    print(f"precision: {args.precision_bits} bit", flush=True)
    print(f"optimization: process fusion (5 -> 3) + warmup + offline precomputation", flush=True)
    print(f"Softmax: {args.softmax_method} | GELU: {args.gelu_method} | ReLU: {args.relu_method}", flush=True)
    if args.softmax_method == 'rk2':
        print(f"  - RK2 clip compare 32-bit: {args.softmax_rk2_use_32bit_compare}", flush=True)
    if args.gelu_method == 'rk8':
        print(f"  - RK8 GELU compare bitwidth: {args.gelu_rk8_compare_bitwidth}", flush=True)
    print("="*80, flush=True)

    # Load data
    dataset = SingleImageDataset(args.image)
    data = dataset[0]

    embedding = data["embedding"].unsqueeze(0).to(device)
    dino_image = data["dino_image"].unsqueeze(0).to(device)

    timing = {}
    comm_stats = {}

    # ========================================================================
    # Process 1: Encoder + DINO (merged, shared warmup)
    # ========================================================================
    print("[1/3] Encoder + DINO (merged process)...", flush=True)
    start_time = time.time()

    output_file_encoder = '/tmp/encoder_optimized.pt'
    output_file_dino = '/tmp/dino_optimized.pt'
    for f in [output_file_encoder, output_file_dino]:
        if os.path.exists(f):
            os.remove(f)

    encoder_dino_args = (
        args.encoder_checkpoint, embedding, args.dino_checkpoint, dino_image, str(device),
        output_file_encoder, output_file_dino, args.precision_bits,
        args.softmax_method, args.softmax_ode_iter, args.softmax_rk2_iter, args.reciprocal_nr_iters,
        args.gelu_method, args.gelu_rk8_compare_bitwidth, args.gelu_fs_terms, args.relu_method, args.use_cuda,
        args.softmax_rk2_use_32bit_compare,
    )

    launcher = MultiProcessLauncher(2, _run_2pc_encoder_and_dino, encoder_dino_args)
    launcher.start()
    launcher.join()
    launcher.terminate()

    encoder_data = torch.load(output_file_encoder)
    w_vector = encoder_data['output']
    if 'comm_stats' in encoder_data:
        comm_stats['encoder'] = encoder_data['comm_stats']
    if 'detailed_stats' in encoder_data:
        comm_stats['encoder_detailed'] = encoder_data['detailed_stats']

    dino_data = torch.load(output_file_dino)
    features = dino_data['features']
    if 'comm_stats' in dino_data:
        comm_stats['dino'] = dino_data['comm_stats']
    if 'detailed_stats' in dino_data:
        comm_stats['dino_detailed'] = dino_data['detailed_stats']

    timing['encoder_dino_time'] = time.time() - start_time
    print(f"  done in {timing['encoder_dino_time']:.2f} seconds", flush=True)

    # ========================================================================
    # Process 2: Points + Pose Projector (merged, shared model loading)
    # ========================================================================
    print("[2/3] Points + Pose Projector (merged process)...", flush=True)
    start_time = time.time()

    output_file_points = '/tmp/points_optimized.pt'
    output_file_pose = '/tmp/pose_optimized.pt'
    for f in [output_file_points, output_file_pose]:
        if os.path.exists(f):
            os.remove(f)

    points_pose_args = (
        args.dino_checkpoint, features, str(device),
        output_file_points, output_file_pose, args.precision_bits, args.relu_method
    )

    launcher = MultiProcessLauncher(2, _run_2pc_points_and_pose, points_pose_args)
    launcher.start()
    launcher.join()
    launcher.terminate()

    points_data = torch.load(output_file_points)
    points_3d = points_data['points_3d']

    pose_data = torch.load(output_file_pose)
    c2w = pose_data['c2w']

    timing['points_pose_time'] = time.time() - start_time
    print(f"  done in {timing['points_pose_time']:.2f} seconds", flush=True)

    # ========================================================================
    # Process 3: Decoder
    # ========================================================================
    print("[3/3] Decoder...", flush=True)
    start_time = time.time()

    output_file_decoder = '/tmp/decoder_optimized.pt'
    if os.path.exists(output_file_decoder):
        os.remove(output_file_decoder)

    decoder_args = (
        args.decoder_checkpoint, w_vector, str(device), output_file_decoder,
        args.precision_bits, args.relu_method, args.use_cuda
    )

    launcher = MultiProcessLauncher(2, _run_2pc_decoder_optimized, decoder_args)
    launcher.start()
    launcher.join()
    launcher.terminate()

    decoder_data = torch.load(output_file_decoder)
    if 'comm_stats' in decoder_data:
        comm_stats['decoder'] = decoder_data['comm_stats']
    if 'detailed_stats' in decoder_data:
        comm_stats['decoder_detailed'] = decoder_data['detailed_stats']

    timing['decoder_time'] = time.time() - start_time
    timing['total_time'] = timing['encoder_dino_time'] + timing['points_pose_time'] + timing['decoder_time']
    print(f"  done in {timing['decoder_time']:.2f} seconds", flush=True)

    # Assemble splats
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
    print(f"\nPLY file: {ply_path}", flush=True)

    # Print summary
    print("\n" + "="*80, flush=True)
    print("Test complete!", flush=True)
    print("="*80, flush=True)
    print(f"total time: {timing['total_time']:.2f} seconds", flush=True)
    print(flush=True)

    print("time breakdown:", flush=True)
    print(f"  Encoder+DINO:     {timing['encoder_dino_time']:6.2f} seconds ({timing['encoder_dino_time']/timing['total_time']*100:4.1f}%)", flush=True)
    print(f"  Points+Pose:      {timing['points_pose_time']:6.2f} seconds ({timing['points_pose_time']/timing['total_time']*100:4.1f}%)", flush=True)
    print(f"  Decoder:          {timing['decoder_time']:6.2f} seconds ({timing['decoder_time']/timing['total_time']*100:4.1f}%)", flush=True)
    print(flush=True)

    # Millionaire offline time
    if args.relu_method == "millionaire":
        encoder_offline = encoder_data.get('millionaire_offline_time', 0.0)
        decoder_offline = decoder_data.get('millionaire_offline_time', 0.0)
        total_offline = encoder_offline + decoder_offline

        if total_offline > 0:
            print("Millionaire offline/online split:", flush=True)
            print(f"  total offline time:       {total_offline:6.2f} seconds (material precomputation)", flush=True)
            print(f"  online time:              {timing['total_time'] - total_offline:6.2f} seconds (actual interaction)", flush=True)
            print(flush=True)

    print("Optimization summary:", flush=True)
    print("  - processes: 5 -> 3 (two fewer startups)", flush=True)
    print("  - warmup: run CrypTen warmup after process startup", flush=True)
    print("  - offline precomputation: Millionaire material precomputation", flush=True)
    print("="*80, flush=True)


if __name__ == "__main__":
    main()
