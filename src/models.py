"""Definitions of the four architectures used in the comparison."""
import tensorflow as tf
from tensorflow.keras import layers, models
from config import IMAGE_SIZE

INPUT_SHAPE = (*IMAGE_SIZE, 3)

def build_simple_cnn(input_shape=INPUT_SHAPE):
    """Baseline CNN trained from scratch."""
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

def build_deep_cnn(input_shape=INPUT_SHAPE):
    """Deeper scratch CNN with Batch Normalization."""
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(256, (3, 3), padding="same", activation="relu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),
    ], name="Deep_CNN")
    return model

def _build_efficientnet_head(base_model, name):
    return models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),
    ], name=name)

def build_efficientnet_fe(input_shape=INPUT_SHAPE):
    """EfficientNetB0 with frozen ImageNet backbone (feature extraction)."""
    base = tf.keras.applications.EfficientNetB0(
        weights="imagenet", include_top=False, input_shape=input_shape
    )
    base.trainable = False
    return _build_efficientnet_head(base, "EfficientNetB0_Feature_Extraction")

def build_efficientnet_ft(input_shape=INPUT_SHAPE):
    """EfficientNetB0 with the complete backbone unfrozen (full fine-tuning)."""
    base = tf.keras.applications.EfficientNetB0(
        weights="imagenet", include_top=False, input_shape=input_shape
    )
    base.trainable = True
    return _build_efficientnet_head(base, "EfficientNetB0_Fine_Tuning")

BUILDERS = {
    "simple_cnn": build_simple_cnn,
    "deep_cnn": build_deep_cnn,
    "efficientnet_fe": build_efficientnet_fe,
    "efficientnet_ft": build_efficientnet_ft,
}
MODEL_TYPES = {
    "simple_cnn": "scratch",
    "deep_cnn": "scratch",
    "efficientnet_fe": "efficientnet",
    "efficientnet_ft": "efficientnet",
}
DISPLAY_NAMES = {
    "simple_cnn": "Simple CNN",
    "deep_cnn": "Deep CNN",
    "efficientnet_fe": "EfficientNetB0 Feature Extraction",
    "efficientnet_ft": "EfficientNetB0 Fine-Tuning",
}
