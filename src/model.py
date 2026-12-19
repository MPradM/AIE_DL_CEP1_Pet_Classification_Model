"""Scoped TensorFlow CNN builder for Pet Classification (Cats vs. Dogs)."""

import tensorflow as tf
from tensorflow.keras import layers, models


def build_pet_cnn(
    input_shape=(128, 128, 3),
    fc_size=32,
    dropout_rate=0.4,
    num_classes=2,
    learning_rate=1e-3,
):
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(32, kernel_size=(5, 5), strides=(1, 1), padding="same", activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2), strides=2, padding="valid"),
            layers.Conv2D(64, kernel_size=(5, 5), strides=(1, 1), padding="same", activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2), strides=2, padding="valid"),
            layers.Flatten(),
            layers.Dense(fc_size, activation="relu"),
            layers.Dropout(dropout_rate),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="pet_classification_cnn",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model