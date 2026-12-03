"""Predict NORMAL/PNEUMONIA for one X-ray image (educational demonstration only)."""
import argparse
import numpy as np
import tensorflow as tf
from PIL import Image
from config import MODELS_DIR, IMAGE_SIZE
from src.models import BUILDERS, MODEL_TYPES

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict the class of one chest X-ray image.")
    parser.add_argument("--model", required=True, choices=sorted(BUILDERS))
    parser.add_argument("--image", required=True, help="Path to an image file.")
    args = parser.parse_args()

    checkpoint = MODELS_DIR / f"best_{args.model}.keras"
    if not checkpoint.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint}. Train it first.")

    image = Image.open(args.image).convert("RGB").resize(IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32)
    if MODEL_TYPES[args.model] == "scratch":
        array /= 255.0
    batch = np.expand_dims(array, axis=0)

    model = tf.keras.models.load_model(checkpoint)
    probability = float(model.predict(batch, verbose=0)[0][0])
    predicted = "PNEUMONIA" if probability >= 0.5 else "NORMAL"
    print(f"Predicted class: {predicted}")
    print(f"P(PNEUMONIA): {probability:.4f}")
    print("Educational output only — not a medical diagnosis.")
