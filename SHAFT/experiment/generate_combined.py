#!/usr/bin/env python3
"""
Generate combined comparison figures for MPC Avatar benchmark results.
"""

import matplotlib.pyplot as plt
import numpy as np

# Set professional academic style
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'axes.linewidth': 1.0,
    'axes.edgecolor': '#333333',
    'axes.labelcolor': '#333333',
    'xtick.color': '#333333',
    'ytick.color': '#333333',
    'text.color': '#333333',
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
})

# Color palette
COLORS = {
    'Ours': '#4472C4',
    'CrypTen+BOLT': '#ED7D31',
    'SHAFT': '#70AD47'
}

HATCHES = {
    'Ours': '',
    'CrypTen+BOLT': '///',
    'SHAFT': '...'
}

# Data
comm_cost = {
    'Softmax': [11.46, 12.51, 17.29],
    'GELU': [3.51, 9.32, 8.33],
    'ReLU': [3.59, 12.35, 12.35],
}

comm_rounds = {
    'Softmax': [481, 1512, 492],
    'GELU': [132, 264, 228],
    'ReLU': [112, 126, 126],
}

methods = ['Ours', 'CrypTen+BOLT', 'SHAFT']
key_ops = ['Softmax', 'GELU', 'ReLU']


def plot_combined_horizontal():
    """text"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    x = np.arange(len(key_ops))
    width = 0.25

    # (a) Communication Cost
    ax = axes[0]
    for i, method in enumerate(methods):
        values = [comm_cost[op][i] for op in key_ops]
        bars = ax.bar(x + (i - 1) * width, values, width,
                     label=method, color=COLORS[method],
                     edgecolor='#333333', linewidth=0.8,
                     hatch=HATCHES[method], alpha=0.9)
        for bar, val in zip(bars, values):
            ax.annotate(f'{val:.1f}',
                       xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                       xytext=(0, 2), textcoords="offset points",
                       ha='center', va='bottom', fontsize=8)

    ax.set_xlabel('Operation')
    ax.set_ylabel('Communication Cost (GB)')
    ax.set_title('(a) Communication Cost', fontweight='bold', pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(key_ops)
    ax.legend(loc='upper right', framealpha=0.95)
    ax.set_ylim(bottom=0, top=20)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # (b) Communication Rounds
    ax = axes[1]
    for i, method in enumerate(methods):
        values = [comm_rounds[op][i] for op in key_ops]
        bars = ax.bar(x + (i - 1) * width, values, width,
                     label=method, color=COLORS[method],
                     edgecolor='#333333', linewidth=0.8,
                     hatch=HATCHES[method], alpha=0.9)
        for bar, val in zip(bars, values):
            ax.annotate(f'{val}',
                       xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                       xytext=(0, 2), textcoords="offset points",
                       ha='center', va='bottom', fontsize=8)

    ax.set_xlabel('Operation')
    ax.set_ylabel('Communication Rounds')
    ax.set_title('(b) Communication Rounds', fontweight='bold', pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(key_ops)
    ax.legend(loc='upper right', framealpha=0.95)
    ax.set_ylim(bottom=0, top=1700)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig('./SHAFT/experiment/combined_horizontal.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('./SHAFT/experiment/combined_horizontal.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: combined_horizontal.pdf/png")


def plot_combined_vertical():
    """text"""
    fig, axes = plt.subplots(2, 1, figsize=(7, 7))

    x = np.arange(len(key_ops))
    width = 0.25

    # (a) Communication Cost
    ax = axes[0]
    for i, method in enumerate(methods):
        values = [comm_cost[op][i] for op in key_ops]
        bars = ax.bar(x + (i - 1) * width, values, width,
                     label=method, color=COLORS[method],
                     edgecolor='#333333', linewidth=0.8,
                     hatch=HATCHES[method], alpha=0.9)
        for bar, val in zip(bars, values):
            ax.annotate(f'{val:.1f}',
                       xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                       xytext=(0, 2), textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)

    ax.set_ylabel('Communication Cost (GB)')
    ax.set_title('(a) Communication Cost', fontweight='bold', pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(key_ops)
    ax.legend(loc='upper right', framealpha=0.95)
    ax.set_ylim(bottom=0, top=20)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # (b) Communication Rounds
    ax = axes[1]
    for i, method in enumerate(methods):
        values = [comm_rounds[op][i] for op in key_ops]
        bars = ax.bar(x + (i - 1) * width, values, width,
                     label=method, color=COLORS[method],
                     edgecolor='#333333', linewidth=0.8,
                     hatch=HATCHES[method], alpha=0.9)
        for bar, val in zip(bars, values):
            ax.annotate(f'{val}',
                       xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                       xytext=(0, 2), textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)

    ax.set_xlabel('Operation')
    ax.set_ylabel('Communication Rounds')
    ax.set_title('(b) Communication Rounds', fontweight='bold', pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(key_ops)
    ax.legend(loc='upper right', framealpha=0.95)
    ax.set_ylim(bottom=0, top=1700)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig('./SHAFT/experiment/combined_vertical.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('./SHAFT/experiment/combined_vertical.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: combined_vertical.pdf/png")


def plot_combined_by_method():
    """text,textmetric"""
    fig, ax = plt.subplots(figsize=(10, 5))

    x = np.arange(len(key_ops))
    width = 0.12
    gap = 0.04

    # text(costtextrounds normalized)
    for i, method in enumerate(methods):
        offset = (i - 1) * (2 * width + gap)

        # Communication Cost
        cost_values = [comm_cost[op][i] for op in key_ops]
        bars1 = ax.bar(x + offset, cost_values, width,
                      label=f'{method} (Cost)' if i == 0 else '',
                      color=COLORS[method], edgecolor='#333333', linewidth=0.6,
                      hatch=HATCHES[method], alpha=0.9)

        # Communication Rounds (normalized to similar scale for visualization)
        rounds_values = [comm_rounds[op][i] / 100 for op in key_ops]  # Scale down
        bars2 = ax.bar(x + offset + width, rounds_values, width,
                      color=COLORS[method], edgecolor='#333333', linewidth=0.6,
                      hatch=HATCHES[method], alpha=0.5)

    ax.set_xlabel('Operation')
    ax.set_ylabel('Value')
    ax.set_xticks(x)
    ax.set_xticklabels(key_ops)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Custom legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=COLORS[m], edgecolor='#333', hatch=HATCHES[m], label=m)
                       for m in methods]
    ax.legend(handles=legend_elements, loc='upper right')

    plt.tight_layout()
    plt.savefig('./SHAFT/experiment/combined_by_method.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('./SHAFT/experiment/combined_by_method.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: combined_by_method.pdf/png")


def plot_combined_dual_axis():
    """textYtextmetrictext"""
    fig, ax1 = plt.subplots(figsize=(9, 5))

    x = np.arange(len(key_ops))
    width = 0.13

    # textYtext: Communication Cost
    ax1.set_xlabel('Operation')
    ax1.set_ylabel('Communication Cost (GB)', color='#333333')

    for i, method in enumerate(methods):
        values = [comm_cost[op][i] for op in key_ops]
        bars = ax1.bar(x + (i - 1) * width - 0.2, values, width,
                      label=f'{method}',
                      color=COLORS[method], edgecolor='#333333', linewidth=0.6,
                      hatch=HATCHES[method], alpha=0.9)

    ax1.set_ylim(bottom=0, top=20)
    ax1.tick_params(axis='y', labelcolor='#333333')
    ax1.spines['top'].set_visible(False)

    # textYtext: Communication Rounds
    ax2 = ax1.twinx()
    ax2.set_ylabel('Communication Rounds', color='#666666')

    for i, method in enumerate(methods):
        values = [comm_rounds[op][i] for op in key_ops]
        bars = ax2.bar(x + (i - 1) * width + 0.2, values, width,
                      color=COLORS[method], edgecolor='#333333', linewidth=0.6,
                      hatch=HATCHES[method], alpha=0.5)

    ax2.set_ylim(bottom=0, top=1700)
    ax2.tick_params(axis='y', labelcolor='#666666')
    ax2.spines['top'].set_visible(False)

    ax1.set_xticks(x)
    ax1.set_xticklabels(key_ops)
    ax1.legend(loc='upper left', framealpha=0.95)

    # textindicates
    ax1.text(0.98, 0.95, 'Solid: Cost\nFaded: Rounds', transform=ax1.transAxes,
             fontsize=9, verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig('./SHAFT/experiment/combined_dual_axis.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('./SHAFT/experiment/combined_dual_axis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: combined_dual_axis.pdf/png")


def plot_combined_clean():
    """text,text"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))

    x = np.arange(len(key_ops))
    width = 0.25

    for ax_idx, (data, ylabel, title, ylim) in enumerate([
        (comm_cost, 'Communication (GB)', '(a) Communication Cost', 20),
        (comm_rounds, 'Rounds', '(b) Communication Rounds', 1700)
    ]):
        ax = axes[ax_idx]
        for i, method in enumerate(methods):
            values = [data[op][i] for op in key_ops]
            bars = ax.bar(x + (i - 1) * width, values, width,
                         label=method, color=COLORS[method],
                         edgecolor='#333333', linewidth=0.6,
                         hatch=HATCHES[method], alpha=0.9)

            # text
            for bar, val in zip(bars, values):
                label = f'{val:.1f}' if isinstance(val, float) and val < 100 else f'{int(val)}'
                ax.annotate(label,
                           xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                           xytext=(0, 1), textcoords="offset points",
                           ha='center', va='bottom', fontsize=8, rotation=0)

        ax.set_xlabel('Operation')
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight='bold', pad=6)
        ax.set_xticks(x)
        ax.set_xticklabels(key_ops)
        ax.set_ylim(bottom=0, top=ylim)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        if ax_idx == 0:
            ax.legend(loc='upper right', framealpha=0.95, fontsize=9)

    plt.tight_layout()
    plt.savefig('./SHAFT/experiment/combined_clean.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('./SHAFT/experiment/combined_clean.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: combined_clean.pdf/png")


if __name__ == '__main__':
    print("Generating combined figures...")

    plot_combined_horizontal()  # text
    plot_combined_vertical()    # text
    plot_combined_clean()       # text(text)

    print("\nAll combined figures generated!")
    print("\nRecommended for paper: combined_clean.pdf")
