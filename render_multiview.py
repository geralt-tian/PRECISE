#!/usr/bin/env python3
"""
Multi-view Rendering Script for 3DGS
====================================
Generate multiple view renderings from a PLY file for paper figures.

Usage:
    python render_multiview.py --ply_path path/to/splats.ply --output_dir ./renders
"""

import os
import sys
import argparse
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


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
    yaw: float = 0.0,      # yaw rotation (text)
    pitch: float = 0.0,    # pitch rotation (text)
    distance: float = 1.0, # camera distance
    look_at: np.ndarray = None  # look-at point
) -> np.ndarray:
    """
    Create camera-to-world transformation matrix.

    Args:
        yaw: Horizontal rotation in degrees (positive = rotate right/look at left side)
        pitch: Vertical rotation in degrees (positive = look from above)
        distance: Distance from look_at point
        look_at: Point to look at (default: origin)

    Returns:
        4x4 camera-to-world matrix
    """
    if look_at is None:
        look_at = np.array([0.0, 0.0, 0.0])

    # Convert to radians
    yaw_rad = math.radians(yaw)
    pitch_rad = math.radians(pitch)

    # Spherical coordinates to Cartesian
    # Camera position on a sphere around look_at point
    x = distance * math.cos(pitch_rad) * math.sin(yaw_rad)
    y = distance * math.sin(pitch_rad)
    z = distance * math.cos(pitch_rad) * math.cos(yaw_rad)

    camera_pos = look_at + np.array([x, y, z])

    # Camera axes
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

    # Camera-to-world matrix
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 0] = right
    c2w[:3, 1] = up
    c2w[:3, 2] = -forward  # OpenGL convention: -Z is forward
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

    # White background
    white_background = torch.ones_like(render_colors)
    render_colors = render_colors * render_alphas + white_background * (1 - render_alphas)

    return render_colors[0]


def save_image(tensor: torch.Tensor, path: str):
    """Save tensor as image."""
    img_np = (torch.clamp(tensor, 0, 1).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(img_np).save(path)
    print(f"Saved: {path}")


def main():
    parser = argparse.ArgumentParser(description="Multi-view rendering for 3DGS")
    parser.add_argument("--ply_path", type=str, required=True, help="Path to PLY file")
    parser.add_argument("--output_dir", type=str, default="./renders", help="Output directory")
    parser.add_argument("--width", type=int, default=550, help="Image width")
    parser.add_argument("--height", type=int, default=802, help="Image height")
    parser.add_argument("--focal", type=float, default=1200, help="Focal length")
    parser.add_argument("--distance", type=float, default=1.0, help="Camera distance")
    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load PLY
    print(f"Loading: {args.ply_path}")
    splats = load_ply_to_splats(args.ply_path)
    print(f"Loaded {splats['means'].shape[0]} Gaussians")

    # Define views: (name, yaw, pitch)
    # front viewtext0text,text,text
    views = [
        ("front", 0, 0),           # front view
        ("left_30", 30, 0),        # left side30text
        ("right_30", -30, 0),      # right side30text
        ("front_up", 0, 15),       # front viewslight top-down view
    ]

    print(f"\nRendering {len(views)} views...")
    print(f"Image size: {args.width}x{args.height}")
    print(f"Focal length: {args.focal}")
    print(f"Camera distance: {args.distance}")
    print("-" * 50)

    for name, yaw, pitch in views:
        print(f"Rendering: {name} (yaw={yaw}°, pitch={pitch}°)")

        # Create camera pose
        camera_pose = create_camera_pose(
            yaw=yaw,
            pitch=pitch,
            distance=args.distance,
            look_at=np.array([0.0, 0.0, 0.0])
        )

        # Render
        rendered = render_splats(
            splats, camera_pose,
            args.width, args.height, args.focal
        )

        # Save
        ply_name = Path(args.ply_path).parent.name
        save_path = output_dir / f"{ply_name}_{name}.png"
        save_image(rendered, str(save_path))

    print("\nDone!")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    main()
