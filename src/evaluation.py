"""Metrics, reports and plots. Positive class is PNEUMONIA (label 1)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve, classification_report,
)
from config import PREDICTION_THRESHOLD, CLASS_NAMES

def calculate_metrics(y_true, probabilities, threshold=PREDICTION_THRESHOLD):
    y_true = np.asarray(y_true).ravel().astype(int)
    probabilities = np.asarray(probabilities).ravel()
    if len(y_true) != len(probabilities):
        raise ValueError(f"Length mismatch: y_true={len(y_true)}, predictions={len(probabilities)}")
    if len(np.unique(y_true)) < 2:
        raise ValueError("Test labels must contain both classes to calculate ROC-AUC.")
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "f1_score": float(f1_score(y_true, predictions, zero_division=0)),
        "auc": float(roc_auc_score(y_true, probabilities)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "threshold": float(threshold),
    }

def save_evaluation(y_true, probabilities, output_dir: Path, model_name: str,
                    history, training_time: float, total_parameters: int,
                    trainable_parameters: int):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    y_true = np.asarray(y_true).ravel().astype(int)
    probabilities = np.asarray(probabilities).ravel()
    predictions = (probabilities >= PREDICTION_THRESHOLD).astype(int)

    metrics = calculate_metrics(y_true, probabilities)
    metrics.update({
        "model": model_name,
        "training_time_seconds": float(training_time),
        "total_parameters": int(total_parameters),
        "trainable_parameters": int(trainable_parameters),
        "test_images": int(len(y_true)),
    })
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=4), encoding="utf-8"
    )

    pd.DataFrame(history.history).to_csv(output_dir / "history.csv", index_label="epoch")
    pd.DataFrame({
        "true_label": [CLASS_NAMES[i] for i in y_true],
        "predicted_label": [CLASS_NAMES[i] for i in predictions],
        "pneumonia_probability": probabilities,
        "correct": (y_true == predictions),
    }).to_csv(output_dir / "predictions.csv", index=False)

    report = classification_report(
        y_true, predictions, labels=[0, 1], target_names=CLASS_NAMES,
        digits=4, zero_division=0
    )
    (output_dir / "classification_report.txt").write_text(report, encoding="utf-8")

    _plot_history(history, output_dir / "training_history.png", model_name)
    _plot_confusion_matrix(y_true, predictions, output_dir / "confusion_matrix.png", model_name)
    _plot_roc(y_true, probabilities, output_dir / "roc_curve.png", model_name, metrics["auc"])
    return metrics

def _plot_history(history, path, title):
    hist = history.history
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(hist.get("accuracy", []), label="Train")
    axes[0].plot(hist.get("val_accuracy", []), label="Validation")
    axes[0].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[0].legend()
    axes[1].plot(hist.get("loss", []), label="Train")
    axes[1].plot(hist.get("val_loss", []), label="Validation")
    axes[1].set(title="Loss", xlabel="Epoch", ylabel="Loss")
    axes[1].legend()
    fig.suptitle(f"Training history — {title}")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

def _plot_confusion_matrix(y_true, predictions, path, title):
    cm = confusion_matrix(y_true, predictions, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set(title=f"Confusion matrix — {title}", xlabel="Predicted class", ylabel="True class")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)

def _plot_roc(y_true, probabilities, path, title, auc_value):
    fpr, tpr, _ = roc_curve(y_true, probabilities)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"AUC = {auc_value:.4f}", linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
    ax.set(xlim=(0, 1), ylim=(0, 1.05), xlabel="False Positive Rate",
           ylabel="True Positive Rate", title=f"ROC curve — {title}")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
