"""Baseline CNN trained from scratch."""
from tensorflow.keras import layers, models
from config import IMAGE_SIZE

INPUT_SHAPE = (*IMAGE_SIZE, 3)


def build_simple_cnn(input_shape=INPUT_SHAPE):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),
    ], name="Simple_CNN")
    return model
