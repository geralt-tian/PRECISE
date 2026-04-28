#!/usr/bin/env python3
"""
Generate combined figure showing Communication Cost, Time, and Rounds.
"""

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'legend.fontsize': 9,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'axes.linewidth': 1.0,
    'axes.edgecolor': '#333333',
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
})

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

methods = ['Ours', 'CrypTen+BOLT', 'SHAFT']
key_ops = ['Softmax', 'GELU', 'ReLU']

# Data from benchmark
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

# WAN time (seconds) - from benchmark
wan_time = {
    'Softmax': [954.58, 1063.30, 1969.06],
    'GELU': [291.72, 774.96, 692.76],
    'ReLU': [298.66, 1027.26, 1027.26],
}


def plot_three_metrics_horizontal():
    """text (1×3)"""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))

    x = np.arange(len(key_ops))
    width = 0.25

    data_list = [
        (comm_cost, 'Communication (GB)', '(a) Communication Cost', None),
        (wan_time, 'Time (s)', '(b) WAN Runtime', None),
        (comm_rounds, 'Rounds', '(c) Communication Rounds', None),
    ]

    for ax_idx, (data, ylabel, title, ylim) in enumerate(data_list):
        ax = axes[ax_idx]
        for i, method in enumerate(methods):
            values = [data[op][i] for op in key_ops]
            bars = ax.bar(x + (i - 1) * width, values, width,
                         label=method, color=COLORS[method],
                         edgecolor='#333333', linewidth=0.6,
                         hatch=HATCHES[method], alpha=0.9)

        ax.set_xlabel('Operation')
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight='bold', pad=6)
        ax.set_xticks(x)
        ax.set_xticklabels(key_ops)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        if ax_idx == 0:
            ax.legend(loc='upper right', framealpha=0.95, fontsize=8)

    plt.tight_layout()
    plt.savefig('./SHAFT/experiment/three_metrics_horizontal.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('./SHAFT/experiment/three_metrics_horizontal.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: three_metrics_horizontal.pdf/png")


def plot_three_metrics_compact():
    """text"""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))

    x = np.arange(len(key_ops))
    width = 0.25

    data_list = [
        (comm_cost, 'Comm. (GB)', '(a) Communication'),
        (wan_time, 'Time (s)', '(b) WAN Runtime'),
        (comm_rounds, 'Rounds', '(c) Rounds'),
    ]

    for ax_idx, (data, ylabel, title) in enumerate(data_list):
        ax = axes[ax_idx]
        max_val = 0
        for i, method in enumerate(methods):
            values = [data[op][i] for op in key_ops]
            max_val = max(max_val, max(values))
            bars = ax.bar(x + (i - 1) * width, values, width,
                         label=method, color=COLORS[method],
                         edgecolor='#333333', linewidth=0.5,
                         hatch=HATCHES[method], alpha=0.9)

        ax.set_xlabel('Operation')
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight='bold', pad=5, fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(key_ops)
        ax.set_ylim(0, max_val * 1.15)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # text
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3,
               bbox_to_anchor=(0.5, 1.02), framealpha=0.95, fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('./SHAFT/experiment/three_metrics_compact.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('./SHAFT/experiment/three_metrics_compact.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: three_metrics_compact.pdf/png")


def plot_normalized_comparison():
    """textcomparisontext - textCrypTen+BOLTtext(100%)"""
    fig, ax = plt.subplots(figsize=(10, 4.5))

    # computetextmetrictext
    total_cost = [sum(comm_cost[op][i] for op in key_ops) for i in range(3)]
    total_time = [sum(wan_time[op][i] for op in key_ops) for i in range(3)]
    total_rounds = [sum(comm_rounds[op][i] for op in key_ops) for i in range(3)]

    # text CrypTen+BOLT (index 1) text
    metrics = ['Comm. Cost', 'WAN Time', 'Rounds']
    normalized = {
        'Ours': [total_cost[0]/total_cost[1]*100, total_time[0]/total_time[1]*100, total_rounds[0]/total_rounds[1]*100],
        'CrypTen+BOLT': [100, 100, 100],
        'SHAFT': [total_cost[2]/total_cost[1]*100, total_time[2]/total_time[1]*100, total_rounds[2]/total_rounds[1]*100],
    }

    x = np.arange(len(metrics))
    width = 0.25

    for i, method in enumerate(methods):
        values = normalized[method]
        bars = ax.bar(x + (i - 1) * width, values, width,
                     label=method, color=COLORS[method],
                     edgecolor='#333333', linewidth=0.6,
                     hatch=HATCHES[method], alpha=0.9)
        for bar, val in zip(bars, values):
            ax.annotate(f'{val:.0f}%',
                       xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                       xytext=(0, 2), textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)

    ax.axhline(y=100, color='#999999', linestyle='--', linewidth=1, alpha=0.7)
    ax.set_xlabel('Metric')
    ax.set_ylabel('Relative to CrypTen+BOLT (%)')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend(loc='upper right', framealpha=0.95)
    ax.set_ylim(0, 130)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig('./SHAFT/experiment/normalized_comparison.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('./SHAFT/experiment/normalized_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: normalized_comparison.pdf/png")


def plot_radar_chart():
    """textcomparison"""
    from math import pi

    # computetextmetrictext (text,text)
    total_cost = [sum(comm_cost[op][i] for op in key_ops) for i in range(3)]
    total_time = [sum(wan_time[op][i] for op in key_ops) for i in range(3)]
    total_rounds = [sum(comm_rounds[op][i] for op in key_ops) for i in range(3)]

    # text0-1text (text)
    max_cost, max_time, max_rounds = max(total_cost), max(total_time), max(total_rounds)

    categories = ['Comm.\nCost', 'WAN\nTime', 'Comm.\nRounds']
    N = len(categories)

    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))

    for i, method in enumerate(methods):
        values = [
            total_cost[i] / max_cost,
            total_time[i] / max_time,
            total_rounds[i] / max_rounds,
        ]
        values += values[:1]

        ax.plot(angles, values, 'o-', linewidth=2, label=method, color=COLORS[method])
        ax.fill(angles, values, alpha=0.15, color=COLORS[method])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), framealpha=0.95)

    plt.tight_layout()
    plt.savefig('./SHAFT/experiment/radar_comparison.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('./SHAFT/experiment/radar_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: radar_comparison.pdf/png")


def plot_stacked_all_metrics():
    """textmetrictext"""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    op_colors = ['#4472C4', '#ED7D31', '#70AD47', '#FFC000', '#5B9BD5', '#A5A5A5']
    x = np.arange(len(methods))
    width = 0.5

    data_list = [
        (comm_cost, 'Communication (GB)', '(a) Communication Cost'),
        (wan_time, 'Time (s)', '(b) WAN Runtime'),
        (comm_rounds, 'Rounds', '(c) Communication Rounds'),
    ]

    for ax_idx, (data, ylabel, title) in enumerate(data_list):
        ax = axes[ax_idx]
        bottom = np.zeros(len(methods))

        for op_idx, op in enumerate(key_ops):
            values = [data[op][i] for i in range(len(methods))]
            ax.bar(x, values, width, label=op, bottom=bottom,
                   color=op_colors[op_idx], edgecolor='white', linewidth=0.5)
            bottom += values

        # Total labels
        for i in range(len(methods)):
            total = sum(data[op][i] for op in key_ops)
            label = f'{total:.1f}' if total < 1000 else f'{int(total)}'
            ax.annotate(label, xy=(i, total), xytext=(0, 3),
                       textcoords="offset points", ha='center', va='bottom',
                       fontsize=9, fontweight='bold')

        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight='bold', pad=6)
        ax.set_xticks(x)
        ax.set_xticklabels(['Ours', 'CrypTen\n+BOLT', 'SHAFT'], fontsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # Shared legend
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3,
               bbox_to_anchor=(0.5, 1.02), framealpha=0.95, fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig('./SHAFT/experiment/stacked_all_metrics.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('./SHAFT/experiment/stacked_all_metrics.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: stacked_all_metrics.pdf/png")


if __name__ == '__main__':
    print("Generating three-metric figures...")

    plot_three_metrics_horizontal()   # text
    plot_three_metrics_compact()      # text
    plot_normalized_comparison()      # textcomparison
    plot_radar_chart()                # text
    plot_stacked_all_metrics()        # text

    print("\nAll figures generated!")
    print("\nRecommended:")
    print("  - three_metrics_compact.pdf (text)")
    print("  - normalized_comparison.pdf (textcomparison)")
