import argparse
from src.training import train_one_model
from src.models import BUILDERS

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train one CNN model.")
    parser.add_argument(
        "--model",
        default="simple_cnn",
        choices=sorted(BUILDERS),
        help="Model key to train (default: simple_cnn).",
    )
    args = parser.parse_args()
    train_one_model(args.model)
