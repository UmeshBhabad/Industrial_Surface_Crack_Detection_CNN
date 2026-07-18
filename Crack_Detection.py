import os
import shutil
import random
import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau


from sklearn.metrics import confusion_matrix, classification_report

# ------------------------------------------------------------
# Step 1: Basic Configuration
# ------------------------------------------------------------

print("=" * 70)
print("        Industrial Surface Crack Detection using CNN")
print("=" * 70)

# Setting Macros(connstants)
ORIGINAL_DATASET = "CrackDataset"

POSITIVE_FOLDER = os.path.join(ORIGINAL_DATASET, "Positive")
NEGATIVE_FOLDER = os.path.join(ORIGINAL_DATASET, "Negative")

PROCESSED_DATASET = "Processed_CrackDataset"

IMAGE_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 15
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# ------------------------------------------------------------
# Step 2: Check Original Dataset
# ------------------------------------------------------------

def check_folder(folder_path):
    if not os.path.exists(folder_path):
        print("ERROR: Folder not found:", folder_path)
        exit()

check_folder(POSITIVE_FOLDER)
check_folder(NEGATIVE_FOLDER)

def get_image_files(folder):
    valid_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    return [
        file for file in os.listdir(folder)
        if file.lower().endswith(valid_extensions)
    ]

positive_images = get_image_files(POSITIVE_FOLDER)
negative_images = get_image_files(NEGATIVE_FOLDER)

print("Original Positive Images:", len(positive_images))
print("Original Negative Images:", len(negative_images))

if len(positive_images) == 0 or len(negative_images) == 0:
    print("ERROR: Positive or Negative folder contains no images.")
    exit()
