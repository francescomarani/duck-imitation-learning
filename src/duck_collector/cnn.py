"""Convolutional network on raw images, a baseline for the model comparison (needs TensorFlow)."""

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

from duck_collector.models import SEED

FILTERS = (16, 32, 64)


def build_cnn(input_shape=(60, 80, 3), num_actions: int = 3) -> keras.Model:
    """Three convolution blocks followed by two dense layers."""
    stack = [layers.Input(shape=input_shape)]
    for filters in FILTERS:
        stack += [
            layers.Conv2D(filters, 3, padding="same"),
            layers.BatchNormalization(),
            layers.Activation("relu"),
            layers.MaxPooling2D(2),
        ]
    stack += [
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_actions, activation="softmax"),
    ]
    return keras.Sequential(stack)


def train_and_predict(train, validation, test_images: np.ndarray) -> np.ndarray:
    """Train on (images, actions) pairs and return the predicted actions of the test images."""
    keras.utils.set_random_seed(SEED)
    model = build_cnn()
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        train[0] / 255.0,
        train[1],
        validation_data=(validation[0] / 255.0, validation[1]),
        batch_size=32,
        epochs=50,
        callbacks=[
            keras.callbacks.EarlyStopping("val_accuracy", patience=10, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=5, min_lr=1e-6),
        ],
        verbose=2,
    )
    return np.argmax(model.predict(test_images / 255.0, verbose=0), axis=1)
