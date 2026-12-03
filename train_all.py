"""Run the four experiments sequentially and build the final comparison."""
from src.models import BUILDERS, DISPLAY_NAMES
from src.training import train_one_model
from compare_results import build_comparison

if __name__ == "__main__":
    print("The four models will be trained one after another.")
    print("If the process is interrupted, rerun an individual model with train_model.py.")
    for model_key in BUILDERS:
        train_one_model(model_key)
    build_comparison()
    print("\nAll four model runs have finished.")
