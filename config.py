"""Central configuration for the complete experiment."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

# Optional: set this to the folder containing chest_xray/, or to chest_xray itself.
# Example (Windows): DATASET_SOURCE = Path(r"D:\datasets\chest_xray")
DATASET_SOURCE = None

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 12
RANDOM_SEED = 42
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
CLASS_MODE = "binary"
PREDICTION_THRESHOLD = 0.5

# Original Kaggle dataset and split strategy used in the supplied project.
KAGGLE_DATASET = "paultimothymooney/chest-xray-pneumonia"
VALIDATION_FRACTION = 0.15

# EfficientNetB0 Fine-Tuning learning rate from the supplied project.
FINE_TUNING_LEARNING_RATE = 1e-5
DEFAULT_LEARNING_RATE = 1e-3

SUPPORTED_IMAGE_EXTENSIONS = {".jpeg", ".jpg", ".png"}
