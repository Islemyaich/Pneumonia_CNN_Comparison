"""Re-evaluate existing .keras checkpoints on the current test set."""
from pathlib import Path
import time
import numpy as np
import tensorflow as tf
from config import DATA_DIR, MODELS_DIR, RESULTS_DIR
from src.data import make_generators
from src.models import BUILDERS, MODEL_TYPES, DISPLAY_NAMES
from src.evaluation import calculate_metrics
import json
import pandas as pd
from sklearn.metrics import classification_report

if __name__ == "__main__":
    for key in BUILDERS:
        checkpoint = MODELS_DIR / f"best_{key}.keras"
        if not checkpoint.exists():
            print(f"[SKIP] Checkpoint not found: {checkpoint}")
            continue
        _, _, test_gen = make_generators(DATA_DIR, MODEL_TYPES[key])
        model = tf.keras.models.load_model(checkpoint)
        test_gen.reset()
        y_true = test_gen.classes
        probs = model.predict(test_gen, verbose=1).ravel()
        out = RESULTS_DIR / key
        out.mkdir(parents=True, exist_ok=True)
        metrics = calculate_metrics(y_true, probs)
        metrics.update({
            "model": DISPLAY_NAMES[key],
            "total_parameters": int(model.count_params()),
            "trainable_parameters": int(sum(np.prod(v.shape) for v in model.trainable_weights)),
            "test_images": int(len(y_true)),
        })
        (out / "reevaluated_metrics.json").write_text(json.dumps(metrics, indent=4), encoding="utf-8")
        pred = (probs >= 0.5).astype(int)
        (out / "reevaluated_classification_report.txt").write_text(
            classification_report(y_true, pred, target_names=["NORMAL", "PNEUMONIA"], digits=4),
            encoding="utf-8",
        )
        print(f"[OK] Re-evaluated {DISPLAY_NAMES[key]}: accuracy={metrics['accuracy']:.4f}")
