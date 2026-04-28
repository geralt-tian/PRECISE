"""
DINOmodel Softmax input/outputprobabilitydistributionanalysistext
=============================================
textDINOv2 ViT-Basemodeltext12textAttentiontext:
- Softmaxinput (logits): Q @ K^T * scale
- Softmaxoutput (probs): softmax(logits)

output:
- textdistributiontext
- textdistributiontext
- textdataJSON
"""

import os
import sys
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms

# text
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class AttentionHook:
    """HooktextAttentiontextlogitstextprobs"""

    def __init__(self):
        self.layer_logits = []  # textlogitstext
        self.layer_probs = []   # textprobstext
        self.handles = []

    def create_hook_fn(self, layer_idx):
        """textcreatetexthookfunction"""
        def hook_fn(module, input, output):
            with torch.no_grad():
                x = input[0]  # [B, N, C]
                B, N, C = x.shape
                num_heads = module.num_heads
                head_dim = C // num_heads
                scale = head_dim ** -0.5

                # computeQKV
                qkv = module.qkv(x).reshape(B, N, 3, num_heads, head_dim)
                q, k, v = qkv.unbind(2)  # [B, N, heads, head_dim]
                q = q.transpose(1, 2)    # [B, heads, N, head_dim]
                k = k.transpose(1, 2)

                # computelogits: Q @ K^T * scale
                logits = (q @ k.transpose(-2, -1)) * scale  # [B, heads, N, N]

                # computeprobs: softmax(logits)
                probs = F.softmax(logits, dim=-1)

                # text
                self.layer_logits[layer_idx].append(logits.detach().cpu())
                self.layer_probs[layer_idx].append(probs.detach().cpu())

        return hook_fn

    def register_hooks(self, model, num_layers=12):
        """textmodeltextAttentiontexthooks"""
        # text
        self.layer_logits = [[] for _ in range(num_layers)]
        self.layer_probs = [[] for _ in range(num_layers)]

        layer_idx = 0
        for name, module in model.named_modules():
            # textAttentiontext
            if hasattr(module, 'qkv') and hasattr(module, 'num_heads'):
                if layer_idx < num_layers:
                    handle = module.register_forward_hook(self.create_hook_fn(layer_idx))
                    self.handles.append(handle)
                    print(f"Registered hook on layer {layer_idx}: {name}")
                    layer_idx += 1

        print(f"Total {layer_idx} attention layers hooked")
        return layer_idx

    def remove_hooks(self):
        """texthooks"""
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def get_statistics(self):
        """computetextdata"""
        stats = {}

        for layer_idx in range(len(self.layer_logits)):
            if not self.layer_logits[layer_idx]:
                continue

            # textbatchtextdata
            logits = torch.cat(self.layer_logits[layer_idx], dim=0)  # [total_B, heads, N, N]
            probs = torch.cat(self.layer_probs[layer_idx], dim=0)

            logits_flat = logits.flatten().numpy()
            probs_flat = probs.flatten().numpy()

            # computeentropy (textquerytextattentiondistribution)
            entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1).mean().item()

            stats[f'layer_{layer_idx}'] = {
                'logits': {
                    'mean': float(logits_flat.mean()),
                    'std': float(logits_flat.std()),
                    'min': float(logits_flat.min()),
                    'max': float(logits_flat.max()),
                    'percentile_1': float(np.percentile(logits_flat, 1)),
                    'percentile_99': float(np.percentile(logits_flat, 99)),
                },
                'probs': {
                    'mean': float(probs_flat.mean()),
                    'std': float(probs_flat.std()),
                    'min': float(probs_flat.min()),
                    'max': float(probs_flat.max()),
                    'entropy': entropy,
                }
            }

        return stats


def load_dino_model(device='cuda'):
    """loadDINOv2 ViT-Basemodel"""
    print("Loading DINOv2 model...")

    # textload
    hub_dir = Path.home() / '.cache/torch/hub/facebookresearch_dinov2_main'

    if hub_dir.exists():
        model = torch.hub.load(str(hub_dir), 'dinov2_vitb14', source='local', pretrained=True)
    else:
        model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')

    model = model.to(device)
    model.eval()

    print(f"DINOv2 model loaded on {device}")
    return model


def load_test_images(image_dir, num_images=5, device='cuda'):
    """loadtesttext"""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    image_dir = Path(image_dir)
    image_files = sorted(list(image_dir.glob('*.png')) + list(image_dir.glob('*.jpg')))[:num_images]

    images = []
    for img_path in image_files:
        img = Image.open(img_path).convert('RGB')
        img_tensor = transform(img)
        images.append(img_tensor)
        print(f"Loaded: {img_path.name}")

    if images:
        batch = torch.stack(images).to(device)
        return batch
    else:
        raise ValueError(f"No images found in {image_dir}")


def plot_distribution_summary(hook, output_path):
    """textdistributiontext"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # textdata
    all_logits = []
    all_probs = []

    for layer_idx in range(len(hook.layer_logits)):
        if hook.layer_logits[layer_idx]:
            logits = torch.cat(hook.layer_logits[layer_idx], dim=0).flatten().numpy()
            probs = torch.cat(hook.layer_probs[layer_idx], dim=0).flatten().numpy()
            all_logits.append(logits)
            all_probs.append(probs)

    all_logits = np.concatenate(all_logits)
    all_probs = np.concatenate(all_probs)

    # Logitsdistribution
    ax = axes[0]
    ax.hist(all_logits, bins=100, density=True, alpha=0.7, color='blue', edgecolor='black')
    ax.set_xlabel('Logits Value (Q @ K^T * scale)', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title(f'Softmax Input (Logits) Distribution\n(All 12 Layers Combined)\nmean={all_logits.mean():.4f}, std={all_logits.std():.4f}', fontsize=12)
    ax.axvline(all_logits.mean(), color='red', linestyle='--', label=f'Mean: {all_logits.mean():.4f}')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Probsdistribution
    ax = axes[1]
    ax.hist(all_probs, bins=100, density=True, alpha=0.7, color='green', edgecolor='black')
    ax.set_xlabel('Probability Value (softmax output)', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title(f'Softmax Output (Probs) Distribution\n(All 12 Layers Combined)\nmean={all_probs.mean():.6f}, std={all_probs.std():.6f}', fontsize=12)
    ax.set_xlim(0, 0.1)  # textdistributiontext
    ax.axvline(all_probs.mean(), color='red', linestyle='--', label=f'Mean: {all_probs.mean():.6f}')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_layer_distributions(hook, output_dir):
    """textdistributiontext"""
    output_dir = Path(output_dir)

    for layer_idx in range(len(hook.layer_logits)):
        if not hook.layer_logits[layer_idx]:
            continue

        logits = torch.cat(hook.layer_logits[layer_idx], dim=0).flatten().numpy()
        probs = torch.cat(hook.layer_probs[layer_idx], dim=0).flatten().numpy()

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Logitsdistribution
        ax = axes[0]
        ax.hist(logits, bins=100, density=True, alpha=0.7, color='blue', edgecolor='black')
        ax.set_xlabel('Logits Value', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_title(f'Layer {layer_idx} - Softmax Input (Logits)\nmean={logits.mean():.4f}, std={logits.std():.4f}', fontsize=12)
        ax.axvline(logits.mean(), color='red', linestyle='--', label=f'Mean: {logits.mean():.4f}')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Probsdistribution
        ax = axes[1]
        ax.hist(probs, bins=100, density=True, alpha=0.7, color='green', edgecolor='black')
        ax.set_xlabel('Probability Value', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_title(f'Layer {layer_idx} - Softmax Output (Probs)\nmean={probs.mean():.6f}, std={probs.std():.6f}', fontsize=12)
        ax.set_xlim(0, 0.1)
        ax.axvline(probs.mean(), color='red', linestyle='--', label=f'Mean: {probs.mean():.6f}')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        output_path = output_dir / f'softmax_distribution_layer_{layer_idx}.png'
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {output_path}")


def plot_layer_comparison(hook, output_path):
    """textlogitsmeantextstandard deviationcomparisontext"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    layer_indices = []
    logits_means = []
    logits_stds = []
    probs_means = []
    probs_stds = []
    entropies = []

    for layer_idx in range(len(hook.layer_logits)):
        if not hook.layer_logits[layer_idx]:
            continue

        logits = torch.cat(hook.layer_logits[layer_idx], dim=0)
        probs = torch.cat(hook.layer_probs[layer_idx], dim=0)

        layer_indices.append(layer_idx)
        logits_means.append(logits.mean().item())
        logits_stds.append(logits.std().item())
        probs_means.append(probs.mean().item())
        probs_stds.append(probs.std().item())

        # computeentropy
        entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1).mean().item()
        entropies.append(entropy)

    # Logitsmean
    ax = axes[0, 0]
    ax.bar(layer_indices, logits_means, color='blue', alpha=0.7)
    ax.set_xlabel('Layer Index', fontsize=12)
    ax.set_ylabel('Mean Logits', fontsize=12)
    ax.set_title('Logits Mean by Layer', fontsize=12)
    ax.grid(True, alpha=0.3)

    # Logitsstandard deviation
    ax = axes[0, 1]
    ax.bar(layer_indices, logits_stds, color='orange', alpha=0.7)
    ax.set_xlabel('Layer Index', fontsize=12)
    ax.set_ylabel('Std Logits', fontsize=12)
    ax.set_title('Logits Std by Layer', fontsize=12)
    ax.grid(True, alpha=0.3)

    # Probsstandard deviation
    ax = axes[1, 0]
    ax.bar(layer_indices, probs_stds, color='green', alpha=0.7)
    ax.set_xlabel('Layer Index', fontsize=12)
    ax.set_ylabel('Std Probs', fontsize=12)
    ax.set_title('Probs Std by Layer', fontsize=12)
    ax.grid(True, alpha=0.3)

    # entropy
    ax = axes[1, 1]
    ax.bar(layer_indices, entropies, color='purple', alpha=0.7)
    ax.set_xlabel('Layer Index', fontsize=12)
    ax.set_ylabel('Entropy', fontsize=12)
    ax.set_title('Attention Entropy by Layer', fontsize=12)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def main():
    # configuration
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    fastavatar_root = Path(__file__).resolve().parents[1]
    image_dir = str(fastavatar_root / 'data' / '369' / 'images')
    output_dir = fastavatar_root / 'softmax_analysis'
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Output directory: {output_dir}")

    # 1. loadmodel
    model = load_dino_model(device)

    # 2. createhooktext
    hook = AttentionHook()
    num_layers = hook.register_hooks(model, num_layers=12)

    # 3. loadtesttext
    print("\nLoading test images...")
    images = load_test_images(image_dir, num_images=5, device=device)
    print(f"Loaded {images.shape[0]} images, shape: {images.shape}")

    # 4. runtext
    print("\nRunning inference...")
    with torch.no_grad():
        _ = model.forward_features(images)
    print("Inference completed")

    # 5. texthooks
    hook.remove_hooks()

    # 6. computetextdata
    print("\nCalculating statistics...")
    stats = hook.get_statistics()

    # savetextdata
    stats_path = output_dir / 'statistics.json'
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"Saved statistics: {stats_path}")

    # 7. text
    print("\nGenerating plots...")

    # textdistributiontext
    plot_distribution_summary(hook, output_dir / 'softmax_distribution_summary.png')

    # textdistributiontext
    plot_layer_distributions(hook, output_dir)

    # textcomparisontext
    plot_layer_comparison(hook, output_dir / 'softmax_layer_comparison.png')

    print("\n" + "="*50)
    print("Analysis completed!")
    print(f"Output directory: {output_dir}")
    print("Generated files:")
    for f in sorted(output_dir.glob('*.png')):
        print(f"  - {f.name}")
    print(f"  - statistics.json")
    print("="*50)


if __name__ == "__main__":
    main()
