import argparse
from src.prepare_dataset import prepare_dataset

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and prepare the chest X-ray dataset.")
    parser.add_argument("--force", action="store_true",
                        help="Rebuild the prepared data folders from the source dataset.")
    args = parser.parse_args()
    prepare_dataset(force=args.force)
