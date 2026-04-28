#!/usr/bin/env python3
"""
Generate 4-subplot figure: Communication, Rounds, LAN Time, WAN Time
"""

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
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

lan_time = {
    'Softmax': [99.68, 109.19, 149.43],
    'GELU': [30.69, 80.42, 71.86],
    'ReLU': [31.44, 106.56, 106.60],
}

wan_time = {
    'Softmax': [1027.79, 1231.19, 1517.79],
    'GELU': [334.25, 830.73, 742.40],
    'ReLU': [342.17, 1068.83, 1068.81],
}


def plot_four_metrics_2x2():
    """2x2 textmetriccomparisontext"""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))

    x = np.arange(len(key_ops))
    width = 0.25

    data_list = [
        (comm_cost, 'Communication (GB)', '(a) Communication Cost'),
        (comm_rounds, 'Rounds', '(b) Communication Rounds'),
        (lan_time, 'Time (s)', '(c) LAN Runtime'),
        (wan_time, 'Time (s)', '(d) WAN Runtime'),
    ]

    for ax_idx, (data, ylabel, title) in enumerate(data_list):
        ax = axes[ax_idx // 2, ax_idx % 2]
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
        ax.set_title(title, fontweight='bold', pad=6)
        ax.set_xticks(x)
        ax.set_xticklabels(key_ops)
        ax.set_ylim(0, max_val * 1.15)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # text
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3,
               bbox_to_anchor=(0.5, 1.02), framealpha=0.95, fontsize=10)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig('./SHAFT/experiment/four_metrics_2x2.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('./SHAFT/experiment/four_metrics_2x2.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: four_metrics_2x2.pdf/png")


def plot_four_metrics_1x4():
    """1x4 text"""
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))

    x = np.arange(len(key_ops))
    width = 0.25

    data_list = [
        (comm_cost, 'Comm. (GB)', '(a) Communication'),
        (comm_rounds, 'Rounds', '(b) Rounds'),
        (lan_time, 'Time (s)', '(c) LAN Time'),
        (wan_time, 'Time (s)', '(d) WAN Time'),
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
        ax.set_title(title, fontweight='bold', pad=5, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(key_ops, fontsize=9)
        ax.set_ylim(0, max_val * 1.15)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # text
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3,
               bbox_to_anchor=(0.5, 1.03), framealpha=0.95, fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig('./SHAFT/experiment/four_metrics_1x4.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('./SHAFT/experiment/four_metrics_1x4.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: four_metrics_1x4.pdf/png")


def plot_four_metrics_compact():
    """text 2x2,text"""
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))

    x = np.arange(len(key_ops))
    width = 0.25

    data_list = [
        (comm_cost, 'Comm. (GB)', '(a) Communication Cost'),
        (comm_rounds, 'Rounds', '(b) Communication Rounds'),
        (lan_time, 'Time (s)', '(c) LAN Runtime'),
        (wan_time, 'Time (s)', '(d) WAN Runtime'),
    ]

    for ax_idx, (data, ylabel, title) in enumerate(data_list):
        ax = axes[ax_idx // 2, ax_idx % 2]
        max_val = 0

        for i, method in enumerate(methods):
            values = [data[op][i] for op in key_ops]
            max_val = max(max_val, max(values))
            bars = ax.bar(x + (i - 1) * width, values, width,
                         label=method, color=COLORS[method],
                         edgecolor='#333333', linewidth=0.5,
                         hatch=HATCHES[method], alpha=0.9)

            # text
            for bar, val in zip(bars, values):
                if val >= 100:
                    label = f'{int(val)}'
                elif val >= 10:
                    label = f'{val:.1f}'
                else:
                    label = f'{val:.2f}'
                ax.annotate(label,
                           xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                           xytext=(0, 1), textcoords="offset points",
                           ha='center', va='bottom', fontsize=7, rotation=0)

        ax.set_xlabel('Operation')
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight='bold', pad=5)
        ax.set_xticks(x)
        ax.set_xticklabels(key_ops)
        ax.set_ylim(0, max_val * 1.22)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    # text
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=3,
               bbox_to_anchor=(0.5, 1.01), framealpha=0.95, fontsize=10)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig('./SHAFT/experiment/four_metrics_compact.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('./SHAFT/experiment/four_metrics_compact.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: four_metrics_compact.pdf/png")


if __name__ == '__main__':
    print("Generating four-metric figures...")

    plot_four_metrics_2x2()      # 2x2 text
    plot_four_metrics_1x4()      # 1x4 text
    plot_four_metrics_compact()  # 2x2 text

    print("\nAll figures generated!")
    print("\nRecommended: four_metrics_compact.pdf (2x2 text)")
