"""Train and evaluate one model, saving its checkpoint and all artifacts."""
from pathlib import Path
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, CSVLogger
from config import (
    DATA_DIR, MODELS_DIR, RESULTS_DIR, EPOCHS, BATCH_SIZE,
    DEFAULT_LEARNING_RATE, FINE_TUNING_LEARNING_RATE,
)
from src.data import make_generators
from src.models import BUILDERS, MODEL_TYPES, DISPLAY_NAMES
from src.evaluation import save_evaluation
from src.seed import set_global_seed

def train_one_model(model_key: str):
    if model_key not in BUILDERS:
        raise ValueError(f"Unknown model '{model_key}'. Choose from: {', '.join(BUILDERS)}")

    set_global_seed()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model_output_dir = RESULTS_DIR / model_key
    model_output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 78)
    print(f"MODEL: {DISPLAY_NAMES[model_key]}")
    print("=" * 78)

    train_gen, val_gen, test_gen = make_generators(DATA_DIR, MODEL_TYPES[model_key])
    model = BUILDERS[model_key]()
    model.summary()

    learning_rate = (FINE_TUNING_LEARNING_RATE if model_key == "efficientnet_ft"
                     else DEFAULT_LEARNING_RATE)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    checkpoint_path = MODELS_DIR / f"best_{model_key}.keras"
    callbacks = [
        ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
        CSVLogger(str(model_output_dir / "keras_training_log.csv"), append=False),
    ]

    start = time.perf_counter()
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )
    training_time = time.perf_counter() - start
    print(f"\nTraining time: {training_time:.2f} seconds")

    # Evaluate the best validation-loss checkpoint, not the last in-memory epoch.
    best_model = tf.keras.models.load_model(checkpoint_path)
    test_gen.reset()
    y_true = test_gen.classes
    probabilities = best_model.predict(test_gen, verbose=1).ravel()

    trainable_parameters = int(sum(np.prod(v.shape) for v in best_model.trainable_weights))
    metrics = save_evaluation(
        y_true=y_true,
        probabilities=probabilities,
        output_dir=model_output_dir,
        model_name=DISPLAY_NAMES[model_key],
        history=history,
        training_time=training_time,
        total_parameters=best_model.count_params(),
        trainable_parameters=trainable_parameters,
    )

    print("\nTest metrics")
    for key in ("accuracy", "precision", "recall", "specificity", "f1_score", "auc"):
        print(f"  {key:14s}: {metrics[key]:.4f}")
    print(f"Saved model: {checkpoint_path}")
    print(f"Saved results: {model_output_dir}")
    return metrics
