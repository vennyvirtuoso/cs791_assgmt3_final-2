import numpy as np
import matplotlib.pyplot as plt
import os

def plot_histogram(normalized_weights, save_path="task1_histogram.png"):
    """
    Plot histogram of normalized importance weights.
    10 bins: [0, 0.1), [0.1, 0.2), ..., [0.9, 1.0]
    """
    # set up 10 bins from 0 to 1
    bins = np.arange(0, 1.1, 0.1)  
    
    # create the figure
    plt.figure(figsize=(10, 6))
    plt.hist(normalized_weights, bins=bins, edgecolor='black', alpha=0.7)
    # label the axes and add title
    plt.xlabel('Normalized Weight')
    plt.ylabel('Number of Samples')
    plt.title('Weight Distribution - Sequential Importance Sampling')
    plt.xticks(bins)
    plt.grid(axis='y', alpha=0.3)
    
    # Add ESS to the plot - source: claude.ai
    ESS = 1.0 / np.sum(np.array(normalized_weights) ** 2)
    plt.text(0.6, plt.ylim()[1] * 0.9, 
             f'ESS = {ESS:.2f} / {len(normalized_weights)}',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    # save the figure
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    print(f"Histogram saved to {save_path}")