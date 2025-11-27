# configs.py
#Configuration file for paths, hyperparameters, etc.
'''
# Dataset paths (update these to your actual paths)
DATA_CONFIG = {
    'data_dir': '/mnt/e/Research_Paper/Paper_6_QC/Code/Datasets/ADSF3',
    'train_dir': '/mnt/e/Research_Paper/Paper_6_QC/Code/Datasets/ADSF3/Train/',
    'val_dir': '/mnt/e/Research_Paper/Paper_6_QC/Code/Datasets/ADSF3/val/',
    'test_dir': '/mnt/e/Research_Paper/Paper_6_QC/Code/Datasets/ADSF3/Test/',
}

# Image parameters
IMG_SIZE = (128, 128)  # Resize images for q1 (Quanvolutional Layer)
BATCH_SIZE = 4
EPOCHS = 10
LEARNING_RATE = 0.001
SEEDS = [32, 42,]# 52, 62, 72]  # For multiple runs

# Model parameters
Q1_SIZE_FILTER = 2
Q1_LAYERS_FILTER = 1
Q1_STRIDE_FILTER = 2
Q1_PADDING = 0
'''

# configs.py
# Configuration file for paths, hyperparameters, etc.

import os  # For environment variables

# Dataset paths (absolute paths for reliability)
DATA_CONFIG = {
    'data_dir': '/mnt/e/Research_Paper/Paper_6_QC/Code/Datasets/ADSF3',
    'train_dir': '/mnt/e/Research_Paper/Paper_6_QC/Code/Datasets/ADSF3/Train/',
    'val_dir': '/mnt/e/Research_Paper/Paper_6_QC/Code/Datasets/ADSF3/val/',
    'test_dir': '/mnt/e/Research_Paper/Paper_6_QC/Code/Datasets/ADSF3/Test/',
}

# Image parameters
IMG_SIZE = (28, 28)  # Resize images for q1 (Quanvolutional Layer) - increased for more detail
BATCH_SIZE = 4  # Reduce if memory issues (e.g., to 2)
EPOCHS = 10  # Increased for better training
LEARNING_RATE = 0.001
SEEDS = [32, 42, 52]  # For multiple runs - added back one for robustness

# Model parameters
Q1_SIZE_FILTER = 2
Q1_LAYERS_FILTER = 1
Q1_STRIDE_FILTER = 2
Q1_PADDING = 0
Q1_CHANNELS = 3  # NEW: For RGB processing in q1

# Optional: Add q2 params if you want to tune
# Q2_REPS = 1  # Reps for RealAmplitudes in q2
