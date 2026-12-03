"""EfficientNetB0 with the complete backbone unfrozen (full fine-tuning)."""
import tensorflow as tf
from tensorflow.keras import layers, models
from config import IMAGE_SIZE

INPUT_SHAPE = (*IMAGE_SIZE, 3)


def build_efficientnet_ft(input_shape=INPUT_SHAPE):
    base = tf.keras.applications.EfficientNetB0(
        weights="imagenet", include_top=False, input_shape=input_shape
    )
    base.trainable = True
    return models.Sequential([
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),
    ], name="EfficientNetB0_Fine_Tuning")
