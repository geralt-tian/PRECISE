#!/usr/bin/env python3
"""
Generate comparison figures for MPC Avatar benchmark results.
Professional academic style with improved color scheme.
"""

import matplotlib.pyplot as plt
import numpy as np

# Set professional academic style
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 11,
    'axes.labelsize': 13,
    'axes.titlesize': 14,
    'legend.fontsize': 10,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'axes.linewidth': 1.2,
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

# Professional academic color palette (colorblind-friendly)
COLORS = {
    'Ours': '#1f77b4',         # Steel blue
    'CrypTen+BOLT': '#ff7f0e', # Orange
    'SHAFT': '#2ca02c'         # Green
}

# Alternative: More muted academic colors
COLORS_ALT = {
    'Ours': '#4472C4',         # Office blue
    'CrypTen+BOLT': '#ED7D31', # Office orange
    'SHAFT': '#70AD47'         # Office green
}

# Hatching patterns for print-friendly distinction
HATCHES = {
    'Ours': '',
    'CrypTen+BOLT': '///',
    'SHAFT': '...'
}

# Data from benchmark_results.md
comm_cost = {
    'MatMul': [2.46, 2.46, 2.46],
    'Softmax': [11.46, 12.51, 17.29],
    'GELU': [3.51, 9.32, 8.33],
    'LayerNorm': [0.22, 0.22, 0.22],
    'ReLU': [3.59, 12.35, 12.35],
    'Other': [0.09, 0.09, 0.09],
}

comm_rounds = {
    'MatMul': [92, 92, 92],
    'Softmax': [481, 1512, 492],
    'GELU': [132, 264, 228],
    'LayerNorm': [650, 650, 650],
    'ReLU': [112, 126, 126],
    'Other': [187, 187, 187],
}

methods = ['Ours', 'CrypTen+BOLT', 'SHAFT']
operations = ['Softmax', 'GELU', 'ReLU', 'MatMul', 'LayerNorm', 'Other']


def plot_grouped_bar(data, title, ylabel, filename):
    """Plot grouped bar chart with professional styling."""
    fig, ax = plt.subplots(figsize=(10, 5))

    x = np.arange(len(operations))
    width = 0.25

    for i, method in enumerate(methods):
        values = [data[op][i] for op in operations]
        bars = ax.bar(x + (i - 1) * width, values, width,
                     label=method, color=COLORS_ALT[method],
                     edgecolor='#333333', linewidth=0.8,
                     hatch=HATCHES[method], alpha=0.9)

    ax.set_xlabel('Operation', fontweight='medium')
    ax.set_ylabel(ylabel, fontweight='medium')
    ax.set_xticks(x)
    ax.set_xticklabels(operations)
    ax.legend(loc='upper right', framealpha=0.95, edgecolor='#cccccc')
    ax.set_ylim(bottom=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {filename}")


def plot_stacked_bar(data, title, ylabel, filename):
    """Plot stacked bar chart with professional styling."""
    fig, ax = plt.subplots(figsize=(8, 5))

    x = np.arange(len(methods))
    width = 0.55

    # Academic color palette for operations
    op_colors = ['#4472C4', '#ED7D31', '#70AD47', '#FFC000', '#5B9BD5', '#A5A5A5']

    bottom = np.zeros(len(methods))

    for op_idx, op in enumerate(operations):
        values = [data[op][i] for i in range(len(methods))]
        bars = ax.bar(x, values, width, label=op, bottom=bottom,
                     color=op_colors[op_idx], edgecolor='white', linewidth=0.8)
        bottom += values

    # Add total labels on top
    for i, method in enumerate(methods):
        total = sum(data[op][i] for op in operations)
        ax.annotate(f'{total:.1f}',
                   xy=(i, total),
                   xytext=(0, 5), textcoords="offset points",
                   ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.set_xlabel('Method', fontweight='medium')
    ax.set_ylabel(ylabel, fontweight='medium')
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.legend(loc='upper right', bbox_to_anchor=(1.22, 1), framealpha=0.95, edgecolor='#cccccc')
    ax.set_ylim(bottom=0, top=max(bottom) * 1.12)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {filename}")


def plot_key_operations_comparison():
    """Plot comparison focusing on key operations (Softmax, GELU, ReLU)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    key_ops = ['Softmax', 'GELU', 'ReLU']
    x = np.arange(len(key_ops))
    width = 0.25

    # Communication Cost
    ax = axes[0]
    for i, method in enumerate(methods):
        values = [comm_cost[op][i] for op in key_ops]
        bars = ax.bar(x + (i - 1) * width, values, width,
                     label=method, color=COLORS_ALT[method],
                     edgecolor='#333333', linewidth=0.8,
                     hatch=HATCHES[method], alpha=0.9)
        for bar, val in zip(bars, values):
            ax.annotate(f'{val:.1f}',
                       xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)

    ax.set_xlabel('Operation', fontweight='medium')
    ax.set_ylabel('Communication Cost (GB)', fontweight='medium')
    ax.set_title('(a) Communication Cost', fontweight='bold', pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(key_ops)
    ax.legend(loc='upper right', framealpha=0.95, edgecolor='#cccccc')
    ax.set_ylim(bottom=0, top=max([max(comm_cost[op]) for op in key_ops]) * 1.2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Communication Rounds
    ax = axes[1]
    for i, method in enumerate(methods):
        values = [comm_rounds[op][i] for op in key_ops]
        bars = ax.bar(x + (i - 1) * width, values, width,
                     label=method, color=COLORS_ALT[method],
                     edgecolor='#333333', linewidth=0.8,
                     hatch=HATCHES[method], alpha=0.9)
        for bar, val in zip(bars, values):
            ax.annotate(f'{val}',
                       xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)

    ax.set_xlabel('Operation', fontweight='medium')
    ax.set_ylabel('Communication Rounds', fontweight='medium')
    ax.set_title('(b) Communication Rounds', fontweight='bold', pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(key_ops)
    ax.legend(loc='upper right', framealpha=0.95, edgecolor='#cccccc')
    ax.set_ylim(bottom=0, top=max([max(comm_rounds[op]) for op in key_ops]) * 1.2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig('./SHAFT/experiment/key_operations_comparison.pdf', dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig('./SHAFT/experiment/key_operations_comparison.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("Saved: key_operations_comparison.pdf/png")


def plot_total_comparison():
    """Plot total communication cost and rounds comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    total_cost = [sum(comm_cost[op][i] for op in operations) for i in range(len(methods))]
    total_rounds = [sum(comm_rounds[op][i] for op in operations) for i in range(len(methods))]

    x = np.arange(len(methods))
    width = 0.5

    # Communication Cost
    ax = axes[0]
    bars = ax.bar(x, total_cost, width,
                  color=[COLORS_ALT[m] for m in methods],
                  edgecolor='#333333', linewidth=0.8)
    for i, (bar, val) in enumerate(zip(bars, total_cost)):
        bar.set_hatch(HATCHES[methods[i]])
        ax.annotate(f'{val:.1f}',
                   xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                   xytext=(0, 5), textcoords="offset points",
                   ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax.set_xlabel('Method', fontweight='medium')
    ax.set_ylabel('Total Communication (GB)', fontweight='medium')
    ax.set_title('(a) Communication Cost', fontweight='bold', pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(bottom=0, top=max(total_cost) * 1.15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # Communication Rounds
    ax = axes[1]
    bars = ax.bar(x, total_rounds, width,
                  color=[COLORS_ALT[m] for m in methods],
                  edgecolor='#333333', linewidth=0.8)
    for i, (bar, val) in enumerate(zip(bars, total_rounds)):
        bar.set_hatch(HATCHES[methods[i]])
        ax.annotate(f'{val}',
                   xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                   xytext=(0, 5), textcoords="offset points",
                   ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax.set_xlabel('Method', fontweight='medium')
    ax.set_ylabel('Total Rounds', fontweight='medium')
    ax.set_title('(b) Communication Rounds', fontweight='bold', pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(bottom=0, top=max(total_rounds) * 1.15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig('./SHAFT/experiment/total_comparison.pdf', dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig('./SHAFT/experiment/total_comparison.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("Saved: total_comparison.pdf/png")


def plot_single_metric_bars():
    """Plot separate clean bar charts for each metric."""
    key_ops = ['Softmax', 'GELU', 'ReLU']
    x = np.arange(len(key_ops))
    width = 0.25

    # Communication Cost only
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, method in enumerate(methods):
        values = [comm_cost[op][i] for op in key_ops]
        bars = ax.bar(x + (i - 1) * width, values, width,
                     label=method, color=COLORS_ALT[method],
                     edgecolor='#333333', linewidth=0.8,
                     hatch=HATCHES[method], alpha=0.9)
        for bar, val in zip(bars, values):
            ax.annotate(f'{val:.1f}',
                       xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)

    ax.set_xlabel('Operation', fontweight='medium')
    ax.set_ylabel('Communication Cost (GB)', fontweight='medium')
    ax.set_xticks(x)
    ax.set_xticklabels(key_ops)
    ax.legend(loc='upper right', framealpha=0.95, edgecolor='#cccccc')
    ax.set_ylim(bottom=0, top=20)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig('./SHAFT/experiment/comm_cost_key_ops.pdf', dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig('./SHAFT/experiment/comm_cost_key_ops.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("Saved: comm_cost_key_ops.pdf/png")

    # Communication Rounds only
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i, method in enumerate(methods):
        values = [comm_rounds[op][i] for op in key_ops]
        bars = ax.bar(x + (i - 1) * width, values, width,
                     label=method, color=COLORS_ALT[method],
                     edgecolor='#333333', linewidth=0.8,
                     hatch=HATCHES[method], alpha=0.9)
        for bar, val in zip(bars, values):
            ax.annotate(f'{val}',
                       xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)

    ax.set_xlabel('Operation', fontweight='medium')
    ax.set_ylabel('Communication Rounds', fontweight='medium')
    ax.set_xticks(x)
    ax.set_xticklabels(key_ops)
    ax.legend(loc='upper right', framealpha=0.95, edgecolor='#cccccc')
    ax.set_ylim(bottom=0, top=1700)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.savefig('./SHAFT/experiment/comm_rounds_key_ops.pdf', dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig('./SHAFT/experiment/comm_rounds_key_ops.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("Saved: comm_rounds_key_ops.pdf/png")


if __name__ == '__main__':
    print("Generating figures with professional academic styling...")

    # 1. Grouped bar chart for communication cost
    plot_grouped_bar(
        comm_cost,
        'Communication Cost Breakdown by Operation',
        'Communication Cost (GB)',
        './SHAFT/experiment/comm_cost_breakdown.pdf'
    )
    plot_grouped_bar(
        comm_cost,
        'Communication Cost Breakdown by Operation',
        'Communication Cost (GB)',
        './SHAFT/experiment/comm_cost_breakdown.png'
    )

    # 2. Grouped bar chart for communication rounds
    plot_grouped_bar(
        comm_rounds,
        'Communication Rounds Breakdown by Operation',
        'Communication Rounds',
        './SHAFT/experiment/comm_rounds_breakdown.pdf'
    )
    plot_grouped_bar(
        comm_rounds,
        'Communication Rounds Breakdown by Operation',
        'Communication Rounds',
        './SHAFT/experiment/comm_rounds_breakdown.png'
    )

    # 3. Stacked bar chart
    plot_stacked_bar(
        comm_cost,
        'Communication Cost Composition',
        'Communication Cost (GB)',
        './SHAFT/experiment/comm_cost_stacked.pdf'
    )
    plot_stacked_bar(
        comm_cost,
        'Communication Cost Composition',
        'Communication Cost (GB)',
        './SHAFT/experiment/comm_cost_stacked.png'
    )

    # 4. Key operations comparison (side-by-side)
    plot_key_operations_comparison()

    # 5. Total comparison
    plot_total_comparison()

    # 6. Single metric bars (cleaner for papers)
    plot_single_metric_bars()

    print("\nAll figures generated successfully!")
    print("\nGenerated files:")
    import os
    for f in sorted(os.listdir('./SHAFT/experiment')):
        if f.endswith(('.pdf', '.png')):
            print(f"  - {f}")
