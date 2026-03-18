#!/usr/bin/env python3
"""
data_plotting_dynamic_titles.py

Generates bar plots (saved as PNGs) of classification accuracy
for MT–MC, MT–MR, and MC–MR, comparing whole-brain vs. probabilistic atlas,

"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Mapping from task abbreviation to color
TASK_COLOR = {
    'MT': '#00BF00',   # vivid green
    'MC': '#FF00FF',   # magenta/pink
    'MR': '#005AFF',   # dark blue
}

def plot_metric(df_acc, df_p, metric_name, col_whole, col_atlas, output_dir):

    vals_w = df_acc[col_whole].values
    vals_a = df_acc[col_atlas].values
    p_w    = df_p[col_whole].values
    p_a    = df_p[col_atlas].values

    # compute mean+SD and extend...
    mean_w, sd_w = np.mean(vals_w), np.std(vals_w, ddof=1)
    mean_a, sd_a = np.mean(vals_a), np.std(vals_a, ddof=1)
    vals_w = np.append(vals_w, mean_w); p_w = np.append(p_w, 1.0)  # no star on mean
    vals_a = np.append(vals_a, mean_a); p_a = np.append(p_a, 1.0)
    err_w = np.concatenate([np.zeros_like(vals_w[:-1]), [sd_w]])
    err_a = np.concatenate([np.zeros_like(vals_a[:-1]), [sd_a]])

    labels = list(df_acc.index) + ['Mean']
    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12,3))
    b1 = ax.bar(x - width/2, vals_w, width, color='0.4', edgecolor='black', yerr=err_w, capsize=5)
    b2 = ax.bar(x + width/2, vals_a, width, color='0.7', edgecolor='black', yerr=err_a, capsize=5)

    # add stars
    for bar, p in zip(b1, p_w):
        if p <= 0.05:
            y = bar.get_height() - 0.01
            ax.text(bar.get_x()+bar.get_width()/2, y, '*', ha='center', va='bottom', fontsize=14)
    for bar, p in zip(b2, p_a):
        if p <= 0.05:
            y = bar.get_height() - 0.01
            ax.text(bar.get_x()+bar.get_width()/2, y, '*', ha='center', va='bottom', fontsize=14)


    # Dynamic colored title
    # Split metric_name ("MT–MC" or "MC-MR", etc.)
    left, right = metric_name.replace('-', '–').split('–')
    # Position parameters
    y_title = 0.92  # figure fraction
    x_center = 0.5
    gap = 0.006
    # Left task
    fig.text(x_center - gap, y_title, left,
             ha='right', va='center', fontsize=16, weight='bold',
             color=TASK_COLOR.get(left, 'black'))
    # Dash
    fig.text(x_center, y_title, '–',
             ha='center', va='center', fontsize=16, color='black', weight='bold',)
    # Right task
    fig.text(x_center + gap, y_title, right,
             ha='left', va='center', fontsize=16, weight='bold',
             color=TASK_COLOR.get(right, 'black'))


    # Plot bars
    ax.bar(x - width/2, vals_w, width,
           color='0.4', edgecolor='black', yerr=err_w, capsize=5,
           label='Feature selection: Whole-brain')
    ax.bar(x + width/2, vals_a, width,
           color='0.7', edgecolor='black', yerr=err_a, capsize=5,
           label='Feature selection: Probabilistic atlas')

    # Styling
    ax.grid(axis='y', linestyle='--', linewidth=0.5, alpha=0.7)
    ax.xaxis.grid(False)
    ax.set_xlabel('Participant', fontsize=12)
    ax.set_ylabel('Classification accuracy', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=0)
    ax.set_ylim(0, 1.15)

    # Legend below
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.45),
              ncol=2, frameon=False)
    fig.subplots_adjust(bottom=0.3)

    # Save figure
    os.makedirs(output_dir, exist_ok=True)
    fname = f"{metric_name.replace('–', '-').replace('-', '_')}_smp.tiff"
    path = os.path.join(output_dir, fname)
    fig.savefig(path, bbox_inches='tight', dpi=300)
    plt.show()
    plt.close(fig)
    print(f"Saved plot to {path}")

def main():
    # Sample data (as before)
    acc_data = {
        'Subject': ['1','2','3','4','5','6','7','8','9','10',
                    '11','12','13','14','15','16','18','19','20','21','22'],
        'MT-MC_whole': [0.44,0.75,0.81,0.94,0.75,1.00,0.94,0.81,1.00,1.00,
                        0.50,1.00,1.00,0.75,0.88,0.75,0.88,0.69,0.94,0.94,1.00],
        'MT-MC_atlas': [0.25,0.88,0.94,0.94,0.75,1.00,0.94,0.88,1.00,1.00,
                        0.50,1.00,0.88,0.75,0.88,0.81,0.88,0.81,0.94,1.00,1.00],
        'MT-MR_whole': [0.56,0.94,0.81,0.69,0.81,1.00,1.00,0.88,1.00,0.94,
                        0.44,0.88,1.00,0.94,0.88,0.94,1.00,0.88,0.94,1.00,1.00],
        'MT-MR_atlas': [0.75,0.94,0.81,0.69,0.81,1.00,0.94,0.88,1.00,0.94,
                        0.50,0.81,1.00,0.88,1.00,1.00,0.75,0.88,1.00,0.94,0.94],
        'MC-MR_whole': [0.56,0.69,0.94,0.88,0.94,1.00,0.94,0.94,1.00,0.88,
                        0.56,0.88,1.00,0.94,0.75,0.94,1.00,0.88,0.94,1.00,1.00],
        'MC-MR_atlas': [0.56,0.81,0.94,0.81,0.88,1.00,0.94,1.00,1.00,1.00,
                        0.63,0.88,1.00,0.94,0.81,1.00,1.00,0.88,0.94,1.00,1.00]
    }
    df_acc = pd.DataFrame(acc_data).set_index('Subject')

    metrics = [
        'MT-MC_whole', 'MT-MC_atlas',
        'MT-MR_whole', 'MT-MR_atlas',
        'MC-MR_whole', 'MC-MR_atlas'
    ]

    means = df_acc[metrics].mean()
    stds = df_acc[metrics].std()

    print("Mean accuracies:")
    print(means)
    print("Standard deviations :")
    print(stds)

    # 2. Permutation test p-values (same shape & index)
    pval_data = {
        'Subject': df_acc.index,
        'MT-MC_whole': [0.926, 0.061, 0.022, 0.005, 0.027, 0.001, 0.005, 0.010, 0.001, 0.001, 0.144, 0.020, 0.001,
                        0.036, 0.009, 0.014, 0.010, 0.010, 0.002, 0.003, 0.001],
        'MT-MC_atlas': [0.991, 0.009, 0.024, 0.003, 0.077, 0.001, 0.006, 0.007, 0.001, 0.001, 0.271, 0.011, 0.001,
                        0.015, 0.012, 0.035, 0.003, 0.012, 0.002, 0.002, 0.001],
        'MT-MR_whole': [0.065, 0.013, 0.034, 0.091, 0.112, 0.001, 0.001, 0.083, 0.001, 0.004, 0.404, 0.074, 0.001,
                        0.005, 0.001, 0.001, 0.213, 0.032, 0.002, 0.004, 0.004],
        'MT-MR_atlas': [0.007, 0.011, 0.031, 0.186, 0.060, 0.001, 0.002, 0.086, 0.001, 0.005, 0.222, 0.162, 0.001,
                        0.013, 0.001, 0.004, 0.367, 0.015, 0.002, 0.004, 0.005],
        'MC-MR_whole': [0.299, 0.081, 0.007, 0.018, 0.146, 0.001, 0.011, 0.002, 0.005, 0.014, 0.248, 0.001, 0.001,
                        0.002, 0.088, 0.003, 0.005, 0.001, 0.004, 0.005, 0.003],
        'MC-MR_atlas': [0.588, 0.016, 0.005, 0.010, 0.156, 0.001, 0.006, 0.001, 0.002, 0.002, 0.357, 0.002, 0.001,
                        0.002, 0.034, 0.003, 0.003, 0.008, 0.003, 0.004, 0.003],
    }
    df_p = pd.DataFrame(pval_data).set_index('Subject')

    metrics = {
        'MT–MC': ('MT-MC_whole', 'MT-MC_atlas'),
        'MT–MR': ('MT-MR_whole', 'MT-MR_atlas'),
        'MC–MR': ('MC-MR_whole', 'MC-MR_atlas'),
    }

    output_dir = "figures"
    for name, (col_whole, col_atlas) in metrics.items():
        plot_metric(df_acc, df_p, name, col_whole, col_atlas, output_dir)

if __name__ == "__main__":
    main()

