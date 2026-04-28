#!/usr/bin/env python3
"""
Multi-view Comparison Script for 3DGS Point Clouds
===================================================
Compare two PLY files by rendering from multiple viewpoints and computing PSNR/SSIM.

Usage:
    python compare_splats_multiview.py \
        --ply1 /path/to/first.ply \
        --ply2 /path/to/second.ply \
        --output_dir ./comparison_results
"""

import os
import sys
import argparse
import math
import json
from pathlib import Path
from typing import Dict, List, Tuple
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@dataclass
class ViewMetrics:
    """Metrics for a single view."""
    view_name: str
    yaw: float
    pitch: float
    psnr: float = 0.0
    ssim: float = 0.0
    lpips: float = -1.0
    l1: float = 0.0
    mse: float = 0.0


def load_ply_to_splats(file_path: str) -> nn.ParameterDict:
    """Load PLY file to splats dictionary."""
    import struct
    from collections import defaultdict

    vertices_data = []
    property_names = []
    num_vertices = 0

    with open(file_path, 'rb') as f:
        while True:
            line = f.readline().decode('ascii').strip()
            if line == 'end_header':
                break
            if line.startswith('element vertex'):
                num_vertices = int(line.split()[-1])
            elif line.startswith('property float'):
                property_names.append(line.split()[-1])

        for _ in range(num_vertices):
            values = struct.unpack(
                f"<{len(property_names)}f",
                f.read(len(property_names) * 4)
            )
            vertices_data.append(values)

    vertex_array = np.array(vertices_data)

    component_indices = defaultdict(list)
    for i, name in enumerate(property_names):
        if name in ['x', 'y', 'z']:
            component_indices['means'].append(i)
        elif name.startswith('scale_'):
            component_indices['scales'].append(i)
        elif name.startswith('rot_'):
            component_indices['quats'].append(i)
        elif name == 'opacity':
            component_indices['opacities'].append(i)
        elif name.startswith('f_dc_'):
            component_indices['sh0'].append(i)
        elif name.startswith('f_rest_'):
            component_indices['shN'].append(i)

    splats = nn.ParameterDict()

    means = vertex_array[:, component_indices['means']]
    splats['means'] = nn.Parameter(torch.from_numpy(means.astype(np.float32)))

    scales = vertex_array[:, component_indices['scales']]
    splats['scales'] = nn.Parameter(torch.from_numpy(scales.astype(np.float32)))

    quats = vertex_array[:, component_indices['quats']]
    splats['quats'] = nn.Parameter(torch.from_numpy(quats.astype(np.float32)))

    opacities = vertex_array[:, component_indices['opacities']].flatten()
    splats['opacities'] = nn.Parameter(torch.from_numpy(opacities.astype(np.float32)))

    sh0_data = vertex_array[:, component_indices['sh0']]
    sh0 = sh0_data.reshape(num_vertices, 3, 1).transpose(0, 2, 1)
    splats['sh0'] = nn.Parameter(torch.from_numpy(sh0.astype(np.float32)))

    if component_indices['shN']:
        shN_data = vertex_array[:, component_indices['shN']]
        num_channels = 3
        shN = shN_data.reshape(num_vertices, num_channels, -1).transpose(0, 2, 1)
        splats['shN'] = nn.Parameter(torch.from_numpy(shN.astype(np.float32)))
    else:
        splats['shN'] = nn.Parameter(torch.zeros(num_vertices, 0, 3, dtype=torch.float32))

    return splats


def create_camera_pose(
    yaw: float = 0.0,
    pitch: float = 0.0,
    distance: float = 1.0,
    look_at: np.ndarray = None
) -> np.ndarray:
    """
    Create camera-to-world transformation matrix.

    Args:
        yaw: Horizontal rotation in degrees
        pitch: Vertical rotation in degrees
        distance: Distance from look_at point
        look_at: Point to look at (default: origin)

    Returns:
        4x4 camera-to-world matrix
    """
    if look_at is None:
        look_at = np.array([0.0, 0.0, 0.0])

    yaw_rad = math.radians(yaw)
    pitch_rad = math.radians(pitch)

    x = distance * math.cos(pitch_rad) * math.sin(yaw_rad)
    y = distance * math.sin(pitch_rad)
    z = distance * math.cos(pitch_rad) * math.cos(yaw_rad)

    camera_pos = look_at + np.array([x, y, z])

    forward = look_at - camera_pos
    forward = forward / np.linalg.norm(forward)

    up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, up)
    if np.linalg.norm(right) < 1e-6:
        up = np.array([0.0, 0.0, 1.0])
        right = np.cross(forward, up)
    right = right / np.linalg.norm(right)

    up = np.cross(right, forward)
    up = up / np.linalg.norm(up)

    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 0] = right
    c2w[:3, 1] = up
    c2w[:3, 2] = -forward
    c2w[:3, 3] = camera_pos

    return c2w


def render_splats(
    splats: nn.ParameterDict,
    camera_pose: np.ndarray,
    width: int,
    height: int,
    focal_length: float
) -> torch.Tensor:
    """Render Gaussian splats from a camera pose."""
    from gsplat.rendering import rasterization

    cx = width / 2.0
    cy = height / 2.0
    K = torch.tensor([
        [focal_length, 0, cx],
        [0, focal_length, cy],
        [0, 0, 1]
    ], dtype=torch.float32, device=device).unsqueeze(0)

    camtoworld = torch.from_numpy(camera_pose).float().to(device).unsqueeze(0)

    means = splats["means"].to(device)
    quats = splats["quats"].to(device)
    scales = torch.exp(splats["scales"].to(device))
    opacities = torch.sigmoid(splats["opacities"].to(device))

    sh0 = splats["sh0"].to(device)
    shN = splats["shN"].to(device)
    colors = torch.cat([sh0, shN], dim=1)

    viewmat = torch.linalg.inv(camtoworld)

    with torch.no_grad():
        render_colors, render_alphas, info = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmat,
            Ks=K,
            width=width,
            height=height,
            packed=False,
            sparse_grad=False,
            sh_degree=3,
            near_plane=0.01,
            far_plane=100.0,
            render_mode='RGB',
        )

    white_background = torch.ones_like(render_colors)
    render_colors = render_colors * render_alphas + white_background * (1 - render_alphas)

    return render_colors[0]


def compute_metrics(img1: torch.Tensor, img2: torch.Tensor) -> Dict[str, float]:
    """
    Compute image quality metrics between two images.

    Args:
        img1: First image [H, W, 3]
        img2: Second image [H, W, 3]

    Returns:
        Dictionary with PSNR, SSIM, L1, MSE values
    """
    from torchmetrics.image import StructuralSimilarityIndexMeasure, PeakSignalNoiseRatio

    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(device)

    # Convert to [B, C, H, W] format
    if img1.dim() == 3:
        img1 = img1.permute(2, 0, 1).unsqueeze(0)
    if img2.dim() == 3:
        img2 = img2.permute(2, 0, 1).unsqueeze(0)

    img1 = torch.clamp(img1, 0, 1)
    img2 = torch.clamp(img2, 0, 1)

    metrics = {
        'psnr': psnr_metric(img1, img2).item(),
        'ssim': ssim_metric(img1, img2).item(),
        'l1': torch.nn.functional.l1_loss(img1, img2).item(),
        'mse': torch.nn.functional.mse_loss(img1, img2).item(),
    }

    # Optional: LPIPS
    try:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        lpips_metric = LearnedPerceptualImagePatchSimilarity(
            net_type="alex", normalize=True
        ).to(device)
        metrics['lpips'] = lpips_metric(img1, img2).item()
    except Exception:
        metrics['lpips'] = -1.0

    return metrics


def save_image(tensor: torch.Tensor, path: str):
    """Save tensor as image."""
    img_np = (torch.clamp(tensor, 0, 1).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(img_np).save(path)


def save_comparison_image(img1: torch.Tensor, img2: torch.Tensor, path: str):
    """Save side-by-side comparison image."""
    img1_np = (torch.clamp(img1, 0, 1).cpu().numpy() * 255).astype(np.uint8)
    img2_np = (torch.clamp(img2, 0, 1).cpu().numpy() * 255).astype(np.uint8)

    # Create side-by-side comparison
    h, w = img1_np.shape[:2]
    combined = np.zeros((h, w * 2 + 10, 3), dtype=np.uint8)
    combined[:, :w] = img1_np
    combined[:, w+10:] = img2_np
    combined[:, w:w+10] = 128  # Gray separator

    Image.fromarray(combined).save(path)


def print_results_table(results: List[ViewMetrics], ply1_name: str, ply2_name: str):
    """Print results in a formatted table."""
    print("\n" + "=" * 90)
    print("MULTI-VIEW COMPARISON RESULTS")
    print("=" * 90)
    print(f"PLY 1: {ply1_name}")
    print(f"PLY 2: {ply2_name}")
    print("-" * 90)

    print(f"{'View':<20} {'Yaw':>8} {'Pitch':>8} {'PSNR(dB)':>12} {'SSIM':>10} {'LPIPS':>10}")
    print("-" * 90)

    for r in results:
        lpips_str = f"{r.lpips:.4f}" if r.lpips >= 0 else "N/A"
        print(f"{r.view_name:<20} {r.yaw:>8.1f} {r.pitch:>8.1f} {r.psnr:>12.2f} {r.ssim:>10.4f} {lpips_str:>10}")

    print("-" * 90)

    # Summary
    avg_psnr = np.mean([r.psnr for r in results])
    avg_ssim = np.mean([r.ssim for r in results])
    std_psnr = np.std([r.psnr for r in results])
    std_ssim = np.std([r.ssim for r in results])

    print(f"{'AVERAGE':<20} {'':<8} {'':<8} {avg_psnr:>12.2f} {avg_ssim:>10.4f}")
    print(f"{'STD DEV':<20} {'':<8} {'':<8} {std_psnr:>12.2f} {std_ssim:>10.4f}")
    print("=" * 90)


def save_results_json(results: List[ViewMetrics], output_path: str,
                      ply1_path: str, ply2_path: str):
    """Save results to JSON file."""
    data = {
        "ply1": ply1_path,
        "ply2": ply2_path,
        "views": [],
        "summary": {}
    }

    for r in results:
        data["views"].append({
            "view_name": r.view_name,
            "yaw": r.yaw,
            "pitch": r.pitch,
            "psnr": r.psnr,
            "ssim": r.ssim,
            "lpips": r.lpips,
            "l1": r.l1,
            "mse": r.mse
        })

    if results:
        data["summary"] = {
            "avg_psnr": float(np.mean([r.psnr for r in results])),
            "avg_ssim": float(np.mean([r.ssim for r in results])),
            "std_psnr": float(np.std([r.psnr for r in results])),
            "std_ssim": float(np.std([r.ssim for r in results])),
            "min_psnr": float(min(r.psnr for r in results)),
            "max_psnr": float(max(r.psnr for r in results)),
            "min_ssim": float(min(r.ssim for r in results)),
            "max_ssim": float(max(r.ssim for r in results)),
            "num_views": len(results)
        }

    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"\nResults saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Compare two PLY files by rendering from multiple viewpoints"
    )

    parser.add_argument(
        "--ply1", type=str, required=True,
        help="Path to first PLY file"
    )
    parser.add_argument(
        "--ply2", type=str, required=True,
        help="Path to second PLY file"
    )
    parser.add_argument(
        "--output_dir", type=str, default="./comparison_results",
        help="Output directory for results"
    )
    parser.add_argument(
        "--width", type=int, default=550,
        help="Render image width"
    )
    parser.add_argument(
        "--height", type=int, default=802,
        help="Render image height"
    )
    parser.add_argument(
        "--focal", type=float, default=1200,
        help="Camera focal length"
    )
    parser.add_argument(
        "--distance", type=float, default=1.0,
        help="Camera distance from origin"
    )
    parser.add_argument(
        "--save_images", action="store_true",
        help="Save rendered images for visual comparison"
    )
    parser.add_argument(
        "--num_views", type=int, default=8,
        help="Number of views to render (evenly spaced around yaw)"
    )

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print("=" * 60)

    # Load PLY files
    print(f"\nLoading PLY 1: {args.ply1}")
    splats1 = load_ply_to_splats(args.ply1)
    print(f"  Gaussians: {splats1['means'].shape[0]}")

    print(f"\nLoading PLY 2: {args.ply2}")
    splats2 = load_ply_to_splats(args.ply2)
    print(f"  Gaussians: {splats2['means'].shape[0]}")

    # Define views
    views = []
    for i in range(args.num_views):
        yaw = (360.0 / args.num_views) * i - 180.0
        views.append((f"view_{i:02d}", yaw, 0.0))

    # Add some pitch variations
    views.extend([
        ("front_up", 0.0, 15.0),
        ("front_down", 0.0, -15.0),
    ])

    print(f"\nRendering {len(views)} views...")
    print(f"Image size: {args.width}x{args.height}")
    print(f"Focal length: {args.focal}")
    print(f"Camera distance: {args.distance}")
    print("-" * 60)

    results = []

    for view_name, yaw, pitch in views:
        print(f"Processing: {view_name} (yaw={yaw:.1f}°, pitch={pitch:.1f}°)")

        # Create camera pose
        camera_pose = create_camera_pose(
            yaw=yaw,
            pitch=pitch,
            distance=args.distance,
            look_at=np.array([0.0, 0.0, 0.0])
        )

        # Render both PLY files
        render1 = render_splats(splats1, camera_pose, args.width, args.height, args.focal)
        render2 = render_splats(splats2, camera_pose, args.width, args.height, args.focal)

        # Compute metrics
        metrics = compute_metrics(render1, render2)

        result = ViewMetrics(
            view_name=view_name,
            yaw=yaw,
            pitch=pitch,
            psnr=metrics['psnr'],
            ssim=metrics['ssim'],
            lpips=metrics['lpips'],
            l1=metrics['l1'],
            mse=metrics['mse']
        )
        results.append(result)

        print(f"  PSNR: {metrics['psnr']:.2f} dB, SSIM: {metrics['ssim']:.4f}")

        # Save images if requested
        if args.save_images:
            save_image(render1, str(output_dir / f"{view_name}_ply1.png"))
            save_image(render2, str(output_dir / f"{view_name}_ply2.png"))
            save_comparison_image(render1, render2, str(output_dir / f"{view_name}_compare.png"))

    # Print results table
    ply1_name = Path(args.ply1).parent.name + "/" + Path(args.ply1).name
    ply2_name = Path(args.ply2).parent.name + "/" + Path(args.ply2).name
    print_results_table(results, ply1_name, ply2_name)

    # Save results to JSON
    json_path = output_dir / "comparison_results.json"
    save_results_json(results, str(json_path), args.ply1, args.ply2)

    print(f"\nOutput directory: {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
