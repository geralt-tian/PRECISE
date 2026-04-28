#!/usr/bin/env python3
"""
Compare PLY files against Ground Truth Image
=============================================
Render PLY files from the same camera pose as the ground truth and compute PSNR/SSIM.

Usage:
    python compare_splats_vs_gt.py \
        --ply1 /path/to/first.ply \
        --ply2 /path/to/second.ply \
        --gt_image /path/to/gt.png \
        --transforms /path/to/transforms.json \
        --output_dir ./comparison_results
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@dataclass
class ComparisonResult:
    """Results for comparing a PLY file against ground truth."""
    ply_name: str
    ply_path: str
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
        'l1': torch.nn.functional.l1_loss(rendered, gt).item(),
        'mse': torch.nn.functional.mse_loss(rendered, gt).item(),
    }

    # Optional: LPIPS
    try:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        lpips_metric = LearnedPerceptualImagePatchSimilarity(
            net_type="alex", normalize=True
        ).to(device)
        metrics['lpips'] = lpips_metric(rendered, gt).item()
    except Exception:
        metrics['lpips'] = -1.0

    return metrics


def load_gt_image(image_path: str) -> torch.Tensor:
    """Load ground truth image as tensor."""
    img = Image.open(image_path).convert('RGB')
    img_np = np.array(img).astype(np.float32) / 255.0
    return torch.from_numpy(img_np).to(device)


def get_camera_params_for_image(transforms_path: str, image_name: str) -> Optional[Dict]:
    """Get camera parameters for a specific image from transforms.json."""
    with open(transforms_path, 'r') as f:
        transforms = json.load(f)

    for frame in transforms['frames']:
        if image_name in frame['file_path']:
            return {
                'transform_matrix': np.array(frame['transform_matrix'], dtype=np.float32),
                'fx': frame['fl_x'],
                'fy': frame['fl_y'],
                'cx': frame['cx'],
                'cy': frame['cy'],
                'width': frame['w'],
                'height': frame['h']
            }

    return None


def save_image(tensor: torch.Tensor, path: str):
    """Save tensor as image."""
    img_np = (torch.clamp(tensor, 0, 1).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(img_np).save(path)


def save_comparison_grid(gt: torch.Tensor, render1: torch.Tensor, render2: torch.Tensor,
                         path: str, labels: List[str]):
    """Save a comparison grid with GT and two rendered images."""
    gt_np = (torch.clamp(gt, 0, 1).cpu().numpy() * 255).astype(np.uint8)
    r1_np = (torch.clamp(render1, 0, 1).cpu().numpy() * 255).astype(np.uint8)
    r2_np = (torch.clamp(render2, 0, 1).cpu().numpy() * 255).astype(np.uint8)

    h, w = gt_np.shape[:2]
    gap = 10
    combined = np.ones((h, w * 3 + gap * 2, 3), dtype=np.uint8) * 255

    combined[:, :w] = gt_np
    combined[:, w+gap:w*2+gap] = r1_np
    combined[:, w*2+gap*2:] = r2_np

    Image.fromarray(combined).save(path)


def print_results(results: List[ComparisonResult], gt_image: str):
    """Print comparison results."""
    print("\n" + "=" * 90)
    print("COMPARISON RESULTS vs GROUND TRUTH")
    print("=" * 90)
    print(f"Ground Truth: {gt_image}")
    print("-" * 90)

    print(f"{'PLY File':<50} {'PSNR(dB)':>12} {'SSIM':>10} {'LPIPS':>10}")
    print("-" * 90)

    for r in results:
        lpips_str = f"{r.lpips:.4f}" if r.lpips >= 0 else "N/A"
        name = r.ply_name[:48] if len(r.ply_name) <= 48 else "..." + r.ply_name[-45:]
        print(f"{name:<50} {r.psnr:>12.2f} {r.ssim:>10.4f} {lpips_str:>10}")

    print("=" * 90)

    # Determine winner
    if len(results) >= 2:
        print("\nComparison:")
        psnr_diff = results[0].psnr - results[1].psnr
        ssim_diff = results[0].ssim - results[1].ssim
        print(f"  PSNR difference: {psnr_diff:+.2f} dB (PLY1 {'better' if psnr_diff > 0 else 'worse'})")
        print(f"  SSIM difference: {ssim_diff:+.4f} (PLY1 {'better' if ssim_diff > 0 else 'worse'})")


def save_results_json(results: List[ComparisonResult], output_path: str,
                      gt_image: str, camera_params: Dict):
    """Save results to JSON file."""
    data = {
        "ground_truth": gt_image,
        "camera_params": {
            "fx": camera_params['fx'],
            "fy": camera_params['fy'],
            "cx": camera_params['cx'],
            "cy": camera_params['cy'],
            "width": camera_params['width'],
            "height": camera_params['height']
        },
        "results": []
    }

    for r in results:
        data["results"].append({
            "ply_name": r.ply_name,
            "ply_path": r.ply_path,
            "psnr": r.psnr,
            "ssim": r.ssim,
            "lpips": r.lpips,
            "l1": r.l1,
            "mse": r.mse
        })

    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"\nResults saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Compare PLY files against ground truth image"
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
        "--gt_image", type=str, required=True,
        help="Path to ground truth image"
    )
    parser.add_argument(
        "--transforms", type=str, required=True,
        help="Path to transforms.json file"
    )
    parser.add_argument(
        "--output_dir", type=str, default="./comparison_vs_gt",
        help="Output directory for results"
    )
    parser.add_argument(
        "--save_images", action="store_true",
        help="Save rendered images for visual comparison"
    )

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print("=" * 60)

    # Get image name from path
    image_name = Path(args.gt_image).name

    # Get camera parameters
    print(f"\nLoading camera parameters for: {image_name}")
    camera_params = get_camera_params_for_image(args.transforms, image_name)

    if camera_params is None:
        print(f"ERROR: Could not find camera parameters for {image_name}")
        return 1

    print(f"  Image size: {camera_params['width']}x{camera_params['height']}")
    print(f"  Focal length: fx={camera_params['fx']:.2f}, fy={camera_params['fy']:.2f}")
    print(f"  Principal point: cx={camera_params['cx']:.2f}, cy={camera_params['cy']:.2f}")

    # Load ground truth image
    print(f"\nLoading ground truth: {args.gt_image}")
    gt_image = load_gt_image(args.gt_image)
    print(f"  Shape: {gt_image.shape}")

    # Load PLY files
    ply_paths = [args.ply1, args.ply2]
    splats_list = []

    for ply_path in ply_paths:
        print(f"\nLoading PLY: {ply_path}")
        splats = load_ply_to_splats(ply_path)
        splats_list.append(splats)
        print(f"  Gaussians: {splats['means'].shape[0]}")

    # Render and compare
    print("\n" + "-" * 60)
    print("Rendering and computing metrics...")
    print("-" * 60)

    results = []
    rendered_images = []

    for i, (ply_path, splats) in enumerate(zip(ply_paths, splats_list)):
        ply_name = Path(ply_path).parent.name + "/" + Path(ply_path).name
        print(f"\nProcessing PLY {i+1}: {ply_name}")

        # Render
        rendered = render_splats(
            splats,
            camera_params['transform_matrix'],
            camera_params['width'],
            camera_params['height'],
            camera_params['fx'],
            camera_params['fy'],
            camera_params['cx'],
            camera_params['cy']
        )
        rendered_images.append(rendered)

        # Compute metrics
        metrics = compute_metrics(rendered, gt_image)

        result = ComparisonResult(
            ply_name=ply_name,
            ply_path=ply_path,
            psnr=metrics['psnr'],
            ssim=metrics['ssim'],
            lpips=metrics['lpips'],
            l1=metrics['l1'],
            mse=metrics['mse']
        )
        results.append(result)

        print(f"  PSNR: {metrics['psnr']:.2f} dB")
        print(f"  SSIM: {metrics['ssim']:.4f}")
        if metrics['lpips'] >= 0:
            print(f"  LPIPS: {metrics['lpips']:.4f}")

        # Save individual rendered image
        if args.save_images:
            save_path = output_dir / f"rendered_ply{i+1}.png"
            save_image(rendered, str(save_path))
            print(f"  Saved: {save_path}")

    # Print results
    print_results(results, args.gt_image)

    # Save comparison grid
    if args.save_images and len(rendered_images) >= 2:
        grid_path = output_dir / "comparison_grid.png"
        save_comparison_grid(
            gt_image, rendered_images[0], rendered_images[1],
            str(grid_path),
            ["Ground Truth", "PLY1", "PLY2"]
        )
        print(f"Comparison grid saved: {grid_path}")

        # Save GT image copy
        gt_save_path = output_dir / "ground_truth.png"
        save_image(gt_image, str(gt_save_path))

    # Save results to JSON
    json_path = output_dir / "comparison_results.json"
    save_results_json(results, str(json_path), args.gt_image, camera_params)

    print(f"\nOutput directory: {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
