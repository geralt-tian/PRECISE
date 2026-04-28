#!/usr/bin/env python3
"""
Compare PLY files against all ground truth images from transforms.json
======================================================================
Render PLY files from all camera poses and compute PSNR/SSIM for each view.
"""

import os
import sys
import json
from pathlib import Path
from typing import Dict, List
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@dataclass
class ViewResult:
    """Results for a single view comparison."""
    image_name: str
    camera_id: str
    yaw: float
    pitch: float
    mpc_psnr: float
    mpc_ssim: float
    plaintext_psnr: float
    plaintext_ssim: float
    psnr_diff: float
    ssim_diff: float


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


def render_splats(
    splats: nn.ParameterDict,
    camera_pose: np.ndarray,
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float
) -> torch.Tensor:
    """Render Gaussian splats from a camera pose with full intrinsics."""
    from gsplat.rendering import rasterization

    K = torch.tensor([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ], dtype=torch.float32, device=device).unsqueeze(0)

    # Convert from OpenGL/NeRF convention to OpenCV convention
    # OpenGL: camera looks at -Z, Y up
    # OpenCV: camera looks at +Z, Y down
    # Flip Y and Z axes
    opengl_to_opencv = np.array([
        [1, 0, 0, 0],
        [0, -1, 0, 0],
        [0, 0, -1, 0],
        [0, 0, 0, 1]
    ], dtype=np.float32)

    camera_pose_opencv = camera_pose @ opengl_to_opencv
    camtoworld = torch.from_numpy(camera_pose_opencv).float().to(device).unsqueeze(0)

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


def compute_metrics(rendered: torch.Tensor, gt: torch.Tensor) -> Dict[str, float]:
    """Compute image quality metrics between rendered and ground truth images."""
    from torchmetrics.image import StructuralSimilarityIndexMeasure, PeakSignalNoiseRatio

    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(device)

    # Convert to [B, C, H, W] format
    if rendered.dim() == 3:
        rendered = rendered.permute(2, 0, 1).unsqueeze(0)
    if gt.dim() == 3:
        gt = gt.permute(2, 0, 1).unsqueeze(0)

    rendered = torch.clamp(rendered, 0, 1)
    gt = torch.clamp(gt, 0, 1)

    metrics = {
        'psnr': psnr_metric(rendered, gt).item(),
        'ssim': ssim_metric(rendered, gt).item(),
    }

    return metrics


def load_gt_image(image_path: str) -> torch.Tensor:
    """Load ground truth image as tensor."""
    img = Image.open(image_path).convert('RGB')
    img_np = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(img_np).to(device)


def save_image(tensor: torch.Tensor, path: str):
    """Save tensor as image."""
    img_np = (torch.clamp(tensor, 0, 1).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(img_np).save(path)


def save_comparison_grid(gt: torch.Tensor, mpc: torch.Tensor, plaintext: torch.Tensor,
                         path: str, image_name: str, mpc_psnr: float, plaintext_psnr: float):
    """Save a comparison grid with GT, MPC, and Plaintext rendered images."""
    from PIL import ImageDraw, ImageFont

    gt_np = (torch.clamp(gt, 0, 1).cpu().numpy() * 255).astype(np.uint8)
    mpc_np = (torch.clamp(mpc, 0, 1).cpu().numpy() * 255).astype(np.uint8)
    pt_np = (torch.clamp(plaintext, 0, 1).cpu().numpy() * 255).astype(np.uint8)

    h, w = gt_np.shape[:2]
    gap = 10
    label_height = 30
    combined = np.ones((h + label_height, w * 3 + gap * 2, 3), dtype=np.uint8) * 255

    # Place images
    combined[label_height:, :w] = gt_np
    combined[label_height:, w+gap:w*2+gap] = mpc_np
    combined[label_height:, w*2+gap*2:] = pt_np

    # Create PIL image for text
    img = Image.fromarray(combined)
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except:
        font = ImageFont.load_default()

    # Add labels
    draw.text((w//2 - 50, 5), "Ground Truth", fill=(0, 0, 0), font=font)
    draw.text((w + gap + w//2 - 80, 5), f"MPC (PSNR: {mpc_psnr:.2f})", fill=(0, 0, 0), font=font)
    draw.text((w*2 + gap*2 + w//2 - 100, 5), f"Plaintext (PSNR: {plaintext_psnr:.2f})", fill=(0, 0, 0), font=font)

    img.save(path)


def compute_camera_angles(transform_matrix: np.ndarray) -> tuple:
    """Compute yaw and pitch angles from camera transform matrix."""
    import math

    x, y, z = transform_matrix[:3, 3]
    distance = math.sqrt(x**2 + y**2 + z**2)
    yaw = math.degrees(math.atan2(x, z))
    pitch = math.degrees(math.asin(y / distance))

    return yaw, pitch


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Compare PLY files against all ground truth images"
    )
    parser.add_argument(
        "--mpc_ply", type=str, required=True,
        help="Path to MPC (encrypted) PLY file"
    )
    parser.add_argument(
        "--plaintext_ply", type=str, required=True,
        help="Path to plaintext PLY file"
    )
    parser.add_argument(
        "--data_dir", type=str, required=True,
        help="Path to data directory containing images and transforms.json"
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Output directory for comparison results"
    )

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print("=" * 80)

    # Load transforms.json
    transforms_path = Path(args.data_dir) / "transforms.json"
    with open(transforms_path, 'r') as f:
        transforms = json.load(f)

    print(f"Found {len(transforms['frames'])} camera views")

    # Load PLY files
    print(f"\nLoading MPC PLY: {args.mpc_ply}")
    mpc_splats = load_ply_to_splats(args.mpc_ply)
    print(f"  Gaussians: {mpc_splats['means'].shape[0]}")

    print(f"\nLoading Plaintext PLY: {args.plaintext_ply}")
    plaintext_splats = load_ply_to_splats(args.plaintext_ply)
    print(f"  Gaussians: {plaintext_splats['means'].shape[0]}")

    # Process each view
    print("\n" + "=" * 80)
    print("Processing all views...")
    print("=" * 80)

    results = []

    for frame in transforms['frames']:
        image_name = Path(frame['file_path']).name
        camera_id = frame['camera_id']
        transform_matrix = np.array(frame['transform_matrix'], dtype=np.float32)

        # Get camera parameters
        fx, fy = frame['fl_x'], frame['fl_y']
        cx, cy = frame['cx'], frame['cy']
        width, height = frame['w'], frame['h']

        # Compute angles
        yaw, pitch = compute_camera_angles(transform_matrix)

        print(f"\n[{image_name}] Camera {camera_id} (yaw={yaw:.1f}°, pitch={pitch:.1f}°)")

        # Load ground truth image
        gt_path = Path(args.data_dir) / "images" / image_name
        gt_image = load_gt_image(str(gt_path))

        # Render MPC
        mpc_rendered = render_splats(
            mpc_splats, transform_matrix, width, height, fx, fy, cx, cy
        )
        mpc_metrics = compute_metrics(mpc_rendered, gt_image)

        # Render Plaintext
        plaintext_rendered = render_splats(
            plaintext_splats, transform_matrix, width, height, fx, fy, cx, cy
        )
        plaintext_metrics = compute_metrics(plaintext_rendered, gt_image)

        # Compute differences
        psnr_diff = mpc_metrics['psnr'] - plaintext_metrics['psnr']
        ssim_diff = mpc_metrics['ssim'] - plaintext_metrics['ssim']

        print(f"  MPC:       PSNR={mpc_metrics['psnr']:.2f} dB, SSIM={mpc_metrics['ssim']:.4f}")
        print(f"  Plaintext: PSNR={plaintext_metrics['psnr']:.2f} dB, SSIM={plaintext_metrics['ssim']:.4f}")
        print(f"  Diff:      ΔPSNR={psnr_diff:+.2f} dB, ΔSSIM={ssim_diff:+.4f}")

        # Save comparison grid
        grid_path = output_dir / f"compare_{image_name}"
        save_comparison_grid(
            gt_image, mpc_rendered, plaintext_rendered,
            str(grid_path), image_name,
            mpc_metrics['psnr'], plaintext_metrics['psnr']
        )

        # Store result
        result = ViewResult(
            image_name=image_name,
            camera_id=camera_id,
            yaw=yaw,
            pitch=pitch,
            mpc_psnr=mpc_metrics['psnr'],
            mpc_ssim=mpc_metrics['ssim'],
            plaintext_psnr=plaintext_metrics['psnr'],
            plaintext_ssim=plaintext_metrics['ssim'],
            psnr_diff=psnr_diff,
            ssim_diff=ssim_diff
        )
        results.append(result)

    # Print summary table
    print("\n" + "=" * 100)
    print("SUMMARY - All Views Comparison")
    print("=" * 100)
    print(f"{'Image':<15} {'Camera':<12} {'Yaw':>8} {'Pitch':>8} {'MPC PSNR':>10} {'PT PSNR':>10} {'ΔPSNR':>10} {'ΔSSIM':>10}")
    print("-" * 100)

    for r in results:
        print(f"{r.image_name:<15} {r.camera_id:<12} {r.yaw:>8.1f} {r.pitch:>8.1f} "
              f"{r.mpc_psnr:>10.2f} {r.plaintext_psnr:>10.2f} {r.psnr_diff:>+10.2f} {r.ssim_diff:>+10.4f}")

    print("-" * 100)

    # Compute averages
    avg_mpc_psnr = np.mean([r.mpc_psnr for r in results])
    avg_pt_psnr = np.mean([r.plaintext_psnr for r in results])
    avg_psnr_diff = np.mean([r.psnr_diff for r in results])
    avg_ssim_diff = np.mean([r.ssim_diff for r in results])

    print(f"{'AVERAGE':<15} {'':<12} {'':<8} {'':<8} "
          f"{avg_mpc_psnr:>10.2f} {avg_pt_psnr:>10.2f} {avg_psnr_diff:>+10.2f} {avg_ssim_diff:>+10.4f}")
    print("=" * 100)

    # Save results to JSON
    json_results = {
        "mpc_ply": args.mpc_ply,
        "plaintext_ply": args.plaintext_ply,
        "data_dir": args.data_dir,
        "views": [
            {
                "image_name": r.image_name,
                "camera_id": r.camera_id,
                "yaw": r.yaw,
                "pitch": r.pitch,
                "mpc_psnr": r.mpc_psnr,
                "mpc_ssim": r.mpc_ssim,
                "plaintext_psnr": r.plaintext_psnr,
                "plaintext_ssim": r.plaintext_ssim,
                "psnr_diff": r.psnr_diff,
                "ssim_diff": r.ssim_diff
            }
            for r in results
        ],
        "summary": {
            "avg_mpc_psnr": avg_mpc_psnr,
            "avg_plaintext_psnr": avg_pt_psnr,
            "avg_psnr_diff": avg_psnr_diff,
            "avg_ssim_diff": avg_ssim_diff,
            "num_views": len(results)
        }
    }

    json_path = output_dir / "comparison_results.json"
    with open(json_path, 'w') as f:
        json.dump(json_results, f, indent=2)

    print(f"\nResults saved to: {json_path}")
    print(f"Comparison images saved to: {output_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
