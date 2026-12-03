"""Build clean comparison tables and charts from the four metrics.json files."""
from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from config import RESULTS_DIR
from src.models import BUILDERS, DISPLAY_NAMES

METRICS = ["accuracy", "precision", "recall", "specificity", "f1_score", "auc"]

def build_comparison():
    comparison_dir = RESULTS_DIR / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in BUILDERS:
        metrics_path = RESULTS_DIR / key / "metrics.json"
        if not metrics_path.exists():
            print(f"[SKIP] No metrics yet for {DISPLAY_NAMES[key]}: {metrics_path}")
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics["model_key"] = key
        metrics["model"] = DISPLAY_NAMES[key]
        rows.append(metrics)

    if not rows:
        print("No model metrics found. Train at least one model first.")
        return None

    df = pd.DataFrame(rows)
    metric_columns = ["model"] + METRICS
    df[metric_columns].to_csv(comparison_dir / "metrics_comparison.csv", index=False)
    df.to_json(comparison_dir / "metrics_comparison.json", orient="records", indent=4)

    compute_cols = ["model", "training_time_seconds", "total_parameters", "trainable_parameters", "test_images"]
    df[[c for c in compute_cols if c in df.columns]].to_csv(
        comparison_dir / "computational_comparison.csv", index=False
    )

    long_df = df.melt(id_vars="model", value_vars=[m for m in METRICS if m in df],
                      var_name="Metric", value_name="Score")
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(13, 6))
    sns.barplot(data=long_df, x="Metric", y="Score", hue="model", ax=ax)
    ax.set(title="Test-set performance comparison", ylim=(0, 1.05), ylabel="Score", xlabel="")
    ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(comparison_dir / "metrics_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    print("\nTEST PERFORMANCE COMPARISON")
    print(df[metric_columns].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nComparison files saved in: {comparison_dir}")
    return df

if __name__ == "__main__":
    build_comparison()
