# Pneumonia CNN Comparison — VS Code project

A clean Python repository to train and compare four image-classification models on the
Kaggle Chest X-Ray Pneumonia dataset:

1. **Simple CNN** — trained from scratch
2. **Deep CNN** — deeper CNN with Batch Normalization
3. **EfficientNetB0 Feature Extraction** — ImageNet backbone frozen
4. **EfficientNetB0 Fine-Tuning** — ImageNet backbone unfrozen

Everything runs from `.py` files. There are **no notebooks** in this project.

## 1. Requirements

- Windows 10/11, Linux or macOS
- Python 3.10 or 3.11 recommended
- VS Code + Python extension
- Internet connection for first dataset download and EfficientNet ImageNet weights
- GPU is optional. CPU training is possible but can be slow.

## 2. Open in VS Code

1. Extract `Pneumonia_CNN_VSCode.zip`.
2. Open the extracted `Pneumonia_CNN_VSCode` folder in VS Code.
3. Open **Terminal → New Terminal**.
4. Create and activate a virtual environment:

### Windows PowerShell
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Linux / macOS
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Dataset

The project expects this structure:

```text
data/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

### Automatic download (recommended)

Run:
```bash
python prepare_data.py
```

The script uses `kagglehub` to download `paultimothymooney/chest-xray-pneumonia`.
It keeps the original test split untouched and creates a deterministic 15% validation
split from the combined original `train` + `val` images (seed 42), matching the
partitioning approach in the supplied Python source.

If Kaggle access requires credentials or automatic download fails, download the dataset
manually from Kaggle and point `DATASET_SOURCE` in `config.py` to the folder containing
`chest_xray/` (or directly to the `chest_xray` folder). Then run `python prepare_data.py`.

**Important:** Do not put the downloaded archive itself in `data/`. The script prepares
the final train/val/test folders for you.

## 4. Run training

First make sure the dataset exists:
```bash
python prepare_data.py
```

Each model has its own training script. Run only the model you want:
```bash
python train_simple_cnn.py
python train_deep_cnn.py
python train_efficientnet_fe.py
python train_efficientnet_ft.py
```

Each command trains only its corresponding model. Alternatively, `train_model.py
--model <model_key>` lets you select one model from the command line. `train_all.py`
is available only if you explicitly want to run all four experiments sequentially.

Default experiment settings are in `config.py`:
- Image size: 224 × 224
- Batch size: 32
- Epochs: 12
- Random seed: 42
- Binary classes: `NORMAL` (0), `PNEUMONIA` (1)
- Threshold: 0.5
- Best checkpoint selected by lowest validation loss

You can change `EPOCHS`, `BATCH_SIZE`, or other settings in `config.py`.
The first EfficientNet run downloads ImageNet pretrained weights.

## 5. Output files

The project automatically creates and fills:

```text
models/
├── best_simple_cnn.keras
├── best_deep_cnn.keras
├── best_efficientnet_fe.keras
└── best_efficientnet_ft.keras

results/
├── simple_cnn/
│   ├── metrics.json
│   ├── history.csv
│   ├── predictions.csv
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── training_history.png
├── deep_cnn/
├── efficientnet_fe/
├── efficientnet_ft/
└── comparison/
    ├── metrics_comparison.csv
    ├── metrics_comparison.json
    ├── metrics_comparison.png
    └── computational_comparison.csv
```

Each model gets its own folder. The `.keras` file is the **best validation-loss
checkpoint**, not necessarily the weights from the final epoch. Metrics and plots are
computed on the same untouched test split.

## 6. Useful commands

Rebuild the comparison tables after training:
```bash
python compare_results.py
```

Evaluate already saved model checkpoints again:
```bash
python evaluate_saved.py
```

Classify one image using a saved model:
```bash
python predict_image.py --model deep_cnn --image "path/to/xray.jpeg"
```

## Notes

- Training is not performed by extracting old notebook outputs. Running this repository
  performs a fresh experiment and creates new results on your machine.
- Training time depends heavily on CPU/GPU, disk speed, TensorFlow version and dataset.
- This is an educational image-classification project, **not a medical diagnostic tool**.
- The original source included several repeated/experimental blocks with different epoch
  counts. This organized repository uses the main 12-epoch experiment configuration
  consistently for all four models so the comparison is controlled.
