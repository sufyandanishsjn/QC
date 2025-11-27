#data_loader.py
import tensorflow as tf
from tensorflow import keras
import numpy as np
from configs import DATA_CONFIG, IMG_SIZE, BATCH_SIZE

def load_datasets():
    """
    Load and preprocess datasets from directories.
    Converts to grayscale for q1 compatibility.
    """
    # Load datasets
    train_ds = keras.utils.image_dataset_from_directory(
        DATA_CONFIG['train_dir'],
        labels='inferred',
        label_mode='int',  # 0: Non-Fire, 1: Fire
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    val_ds = keras.utils.image_dataset_from_directory(
        DATA_CONFIG['val_dir'],
        labels='inferred',
        label_mode='int',
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )
    test_ds = keras.utils.image_dataset_from_directory(
        DATA_CONFIG['test_dir'],
        labels='inferred',
        label_mode='int',
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # Convert to grayscale and normalize
    def preprocess(image, label):
        #image = tf.image.rgb_to_grayscale(image)  # Convert to grayscale for q1
        image = image / 255.0  # Normalize
        return image, label

    train_ds = train_ds.map(preprocess)
    val_ds = val_ds.map(preprocess)
    test_ds = test_ds.map(preprocess)

    # Convert to NumPy arrays for q1 processing
    def ds_to_numpy(ds):
        images, labels = [], []
        for img_batch, lbl_batch in ds:
            images.extend(img_batch.numpy())
            labels.extend(lbl_batch.numpy())
        return np.array(images), np.array(labels)

    train_images, train_labels = ds_to_numpy(train_ds)
    val_images, val_labels = ds_to_numpy(val_ds)
    test_images, test_labels = ds_to_numpy(test_ds)

    return (train_images, train_labels), (val_images, val_labels), (test_images, test_labels)