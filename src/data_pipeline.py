"""Dataset auditing and tf.data pipeline helpers for Cats vs. Dogs."""

import os
import numpy as np
import pandas as pd
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers

VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def audit_split(split_dir: str):
    rows, corrupt = [], []
    for folder_name in sorted(os.listdir(split_dir)):
        folder_path = os.path.join(split_dir, folder_name)
        if not os.path.isdir(folder_path) or folder_name == ".DS_Store":
            continue
        widths, heights, modes = [], [], set()
        valid_count = 0
        for fname in sorted(os.listdir(folder_path)):
            fpath = os.path.join(folder_path, fname)
            if not os.path.isfile(fpath) or fname == ".DS_Store" or not fname.lower().endswith(VALID_EXTS):
                continue
            try:
                with Image.open(fpath) as im:
                    im.verify()
                with Image.open(fpath) as im:
                    w, h = im.size
                    widths.append(w)
                    heights.append(h)
                    modes.add(im.mode)
                valid_count += 1
            except Exception as err:
                corrupt.append((folder_name, fname, str(err)))
        rows.append(
            {
                "class": folder_name.strip().lower(),
                "raw_folder": folder_name,
                "image_count": valid_count,
                "color_modes": ", ".join(sorted(modes)) if modes else "N/A",
                "median_w_h": (int(np.median(widths)), int(np.median(heights))) if widths else None,
            }
        )
    return pd.DataFrame(rows), corrupt


def build_datasets(train_dir: str, test_dir: str, image_size=(128, 128), batch_size=32, seed=42):
    raw_train = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="categorical",
        image_size=image_size,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )
    raw_test = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="categorical",
        image_size=image_size,
        batch_size=batch_size,
        shuffle=False,
    )
    rescale = layers.Rescaling(1.0 / 255.0)
    train_iter = (
        raw_train.map(lambda x, y: (rescale(x), y), num_parallel_calls=tf.data.AUTOTUNE)
        .repeat()
        .prefetch(tf.data.AUTOTUNE)
    )
    test_ds = raw_test.map(lambda x, y: (rescale(x), y), num_parallel_calls=tf.data.AUTOTUNE).prefetch(
        tf.data.AUTOTUNE
    )
    return train_iter, test_ds, raw_train.class_names