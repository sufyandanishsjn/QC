
#utils.py
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def plot_violin(df, title, save_path):
    plt.figure(figsize=(8, 6))
    # Changed y='Loss' to y='Train_Loss' to match DataFrame columns
    #sns.violinplot(x='Seed', y='Train_Loss', data=df, inner='quartile', palette='Set2')
    sns.violinplot(x='Seed', y='Train_Loss', data=df, inner='quartile', hue='Seed', palette='Set2', legend=False)
    plt.title(title)
    plt.xlabel('Random Seed')
    plt.ylabel('Training Loss per Epoch')
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    plt.savefig(save_path, dpi=500)