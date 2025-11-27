#visualization.py
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

def plot_training_loss(epochs_range, train_loss, val_loss):
    """Plot and save training and validation loss curves."""
    plt.figure(figsize=(8, 6))
    plt.plot(epochs_range, train_loss, label='Train Loss', color='blue')
    plt.plot(epochs_range, val_loss, label='Val Loss', color='red')
    plt.title('Training and Validation Loss Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('training_loss.png', dpi=300)
    plt.show()

def plot_training_accuracy(epochs_range, train_acc, val_acc):
    """Plot and save training and validation accuracy curves."""
    plt.figure(figsize=(8, 6))
    plt.plot(epochs_range, train_acc, label='Train Accuracy', color='green')
    plt.plot(epochs_range, val_acc, label='Val Accuracy', color='orange')
    plt.title('Training and Validation Accuracy Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('training_accuracy.png', dpi=300)
    plt.show()

def plot_confusion_matrix(cm_percent):
    """Plot and save confusion matrix heatmap."""
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm_percent, annot=True, fmt='.1f', cmap='Blues', xticklabels=['Non-Fire', 'Fire'], yticklabels=['Non-Fire', 'Fire'])
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix (%)')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300)
    plt.show()

def plot_violin_loss(df):
    """Plot and save violin plot for training loss distribution across seeds."""
    plt.figure(figsize=(8, 6))
    sns.violinplot(x='Seed', y='Train_Loss', data=df, inner='quartile', hue='Seed', palette='Set2', legend=False)
    plt.title('Training Loss Distribution Across Seeds (ADSF3)')
    plt.xlabel('Random Seed')
    plt.ylabel('Training Loss per Epoch')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('violinplot_loss_hybrid.png', dpi=300)
    plt.show()

def plot_q1_feature_maps(op_train_q1, num_channels=4):
    """Plot and save feature maps from q1 for the first image."""
    fig, axes = plt.subplots(1, num_channels, figsize=(12, 3))
    for i in range(num_channels):
        axes[i].imshow(op_train_q1[0, :, :, i], cmap='gray')
        axes[i].set_title(f'q1 Channel {i}')
        axes[i].axis('off')
    plt.tight_layout()
    plt.savefig('q1_feature_maps.png', dpi=300)
    plt.show()

def plot_model_comparison(baseline_acc, hybrid_acc):
    """Plot and save bar chart comparing baseline and hybrid model accuracy."""
    plt.figure(figsize=(6, 4))
    plt.bar(['Baseline (MobileViT)', 'Hybrid (q1+MobileViT+q2)'], [baseline_acc, hybrid_acc], color=['skyblue', 'salmon'])
    plt.ylabel('Validation Accuracy')
    plt.title('Model Comparison: Baseline vs. Hybrid')
    plt.ylim(0, 1)  # Assuming accuracy is 0-1
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=300)
    plt.show()