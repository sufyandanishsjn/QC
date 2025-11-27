'''#main.py
import numpy as np
import torch
from torch.utils.data import DataLoader
from data_loader import load_datasets
from models import Quanvolutional_Layer, create_mobilevit, HybridModel
from train import train_model, evaluate_model, run_multiple_seeds
from utils import plot_violin
from configs import EPOCHS, LEARNING_RATE, SEEDS

# Set seeds
np.random.seed(0)
torch.manual_seed(0)

# Load datasets
(train_images, train_labels), (val_images, val_labels), (test_images, test_labels) = load_datasets()

# Instantiate q1 and process images
q1 = Quanvolutional_Layer()
op_train_q1 = q1.call(train_images)
op_val_q1 = q1.call(val_images)
op_test_q1 = q1.call(test_images)

# Save q1 outputs
np.save('ADSF3_op_train_q1.npy', op_train_q1)
np.save('ADSF3_op_val_q1.npy', op_val_q1)
np.save('ADSF3_op_test_q1.npy', op_test_q1)

# Create MobileViT (replacing classical CNN)
mobilevit = create_mobilevit(op_train_q1.shape[1:])

# Prepare PyTorch DataLoaders (using q1 outputs)
train_data = [(op_train_q1[i], train_labels[i]) for i in range(len(op_train_q1))]
val_data = [(op_val_q1[i], val_labels[i]) for i in range(len(op_val_q1))]
test_data = [(op_test_q1[i], test_labels[i]) for i in range(len(op_test_q1))]
train_loader = DataLoader(train_data, shuffle=True, batch_size=4)
val_loader = DataLoader(val_data, shuffle=False, batch_size=4)
test_loader = DataLoader(test_data, shuffle=False, batch_size=4)

# Train and evaluate hybrid model (now with progress and validation)
model, train_loss, train_acc, val_loss, val_acc = train_model(HybridModel(mobilevit), train_loader, val_loader, EPOCHS, LEARNING_RATE)
evaluate_model(model, test_loader)

# Run multiple seeds and plot
df = run_multiple_seeds(mobilevit, train_loader, val_loader, SEEDS, EPOCHS, LEARNING_RATE)
plot_violin(df, 'Hybrid Model Training Loss Distribution across Seeds (ADSF3)', 'violinplot_loss_hybrid.png')
'''
# main.py
import numpy as np
import torch
from torch.utils.data import DataLoader
from data_loader import load_datasets
from models import Quanvolutional_Layer, create_mobilevit, HybridModel
from train import train_model, evaluate_model, run_multiple_seeds
from visualization import (  # Import visualization functions
    plot_training_loss, plot_training_accuracy, plot_confusion_matrix,
    plot_violin_loss, plot_q1_feature_maps, plot_model_comparison
)
from configs import EPOCHS, LEARNING_RATE, SEEDS
import tensorflow as tf
from tqdm import tqdm  # Added for progress bars

# Set seeds
np.random.seed(0)
tf.random.set_seed(0)
torch.manual_seed(0)

# Load datasets (add progress and status)
print("Loading datasets...")
with tqdm(total=3, desc="Datasets", unit="set") as pbar:
    (train_images, train_labels), (val_images, val_labels), (test_images, test_labels) = load_datasets()
    pbar.update(3)  # All datasets loaded
print(f"Train: {len(train_images)} images, Val: {len(val_images)} images, Test: {len(test_images)} images")

# Instantiate q1 and process images (add status and progress)
print("Initializing q1 (Quanvolutional Layer)...")
q1 = Quanvolutional_Layer()
print("Processing images with q1...")
op_train_q1 = q1.call(train_images)
op_val_q1 = q1.call(val_images)
op_test_q1 = q1.call(test_images)

# Save q1 outputs (add status)
print("Saving q1 outputs...")
np.save('ADSF3_op_train_q1.npy', op_train_q1)
np.save('ADSF3_op_val_q1.npy', op_val_q1)
np.save('ADSF3_op_test_q1.npy', op_test_q1)
print("q1 outputs saved.")

# Create MobileViT (add status)
print("Creating MobileViT model...")
mobilevit = create_mobilevit(op_train_q1.shape[1:])

# Prepare PyTorch DataLoaders (add status)
print("Preparing DataLoaders...")
train_data = [(op_train_q1[i], train_labels[i]) for i in range(len(op_train_q1))]
val_data = [(op_val_q1[i], val_labels[i]) for i in range(len(op_val_q1))]
test_data = [(op_test_q1[i], test_labels[i]) for i in range(len(op_test_q1))]
train_loader = DataLoader(train_data, shuffle=True, batch_size=4)
val_loader = DataLoader(val_data, shuffle=False, batch_size=4)
test_loader = DataLoader(test_data, shuffle=False, batch_size=4)
print("DataLoaders ready.")

# Train hybrid model (add status)
print("Starting training...")
model, train_loss, train_acc, val_loss, val_acc = train_model(HybridModel(mobilevit), train_loader, val_loader, EPOCHS, LEARNING_RATE)

# Evaluate and get confusion matrix (add status)
print("Evaluating model...")
cm = evaluate_model(model, test_loader)
cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

# Run multiple seeds (add status)
print("Running multiple seeds...")
df = run_multiple_seeds(mobilevit, train_loader, val_loader, SEEDS, EPOCHS, LEARNING_RATE)

# Visualizations (add status)
print("Generating visualizations...")
epochs_range = range(1, len(train_loss) + 1)
plot_training_loss(epochs_range, train_loss, val_loss)
plot_training_accuracy(epochs_range, train_acc, val_acc)
plot_confusion_matrix(cm_percent)
plot_violin_loss(df)
plot_q1_feature_maps(op_train_q1)

# Baseline comparison (fixed from earlier review: use Model instead of Sequential)
print("Running baseline comparison...")
baseline_model = tf.keras.Model(inputs=mobilevit.input, outputs=tf.keras.layers.Dense(2, activation='softmax')(mobilevit.output))
baseline_model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
baseline_history = baseline_model.fit(op_train_q1, train_labels, validation_data=(op_val_q1, val_labels), epochs=10, verbose=0)
baseline_acc = baseline_history.history['val_accuracy'][-1]
hybrid_acc = val_acc[-1]
plot_model_comparison(baseline_acc, hybrid_acc)
print("Baseline comparison and visualizations complete. Project finished!")
