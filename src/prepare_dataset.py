"""Download (if needed) and prepare the reproducible train/validation/test split."""
from pathlib import Path
import random
import shutil
from config import (
    DATA_DIR, DATASET_SOURCE, KAGGLE_DATASET, RANDOM_SEED,
    VALIDATION_FRACTION, SUPPORTED_IMAGE_EXTENSIONS,
)

def _find_chest_xray_folder(source: Path) -> Path:
    source = Path(source)
    if (source / "train").is_dir() and (source / "test").is_dir():
        return source
    matches = [p for p in source.rglob("chest_xray")
               if (p / "train").is_dir() and (p / "test").is_dir()]
    if matches:
        return matches[0]
    raise FileNotFoundError(
        f"Could not find a chest_xray folder containing train/ and test/ under: {source}"
    )

def _download_dataset() -> Path:
    if DATASET_SOURCE:
        return _find_chest_xray_folder(Path(DATASET_SOURCE).expanduser())
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "kagglehub is not installed. Run `pip install -r requirements.txt`, "
            "or set DATASET_SOURCE in config.py to your downloaded dataset folder."
        ) from exc
    print(f"Downloading Kaggle dataset: {KAGGLE_DATASET}")
    downloaded = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    return _find_chest_xray_folder(downloaded)

def _images(folder: Path):
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )

def prepare_dataset(force: bool = False) -> None:
    expected = [DATA_DIR / split / cls for split in ("train", "val", "test")
                for cls in ("NORMAL", "PNEUMONIA")]
    if not force and all(p.is_dir() and any(p.iterdir()) for p in expected):
        print(f"Prepared dataset already exists: {DATA_DIR}")
        print("Use `python prepare_data.py --force` to rebuild it.")
        return

    source = _download_dataset()
    print(f"Dataset source: {source}")

    # Build in a temporary folder so a failed preparation does not leave partial data.
    temp_dir = DATA_DIR.with_name(DATA_DIR.name + "_preparing")
    if temp_dir.exists():
        shutil.rmtree(temp_dir)
    for split in ("train", "val", "test"):
        for cls in ("NORMAL", "PNEUMONIA"):
            (temp_dir / split / cls).mkdir(parents=True, exist_ok=True)

    # Keep the official test split untouched.
    for cls in ("NORMAL", "PNEUMONIA"):
        test_files = _images(source / "test" / cls)
        if not test_files:
            raise FileNotFoundError(f"No images found in {source / 'test' / cls}")
        for image_path in test_files:
            shutil.copy2(image_path, temp_dir / "test" / cls / image_path.name)

    # Merge original train + val, then split each class independently.
    rng = random.Random(RANDOM_SEED)
    for cls in ("NORMAL", "PNEUMONIA"):
        pool = []
        for split in ("train", "val"):
            folder = source / split / cls
            if folder.is_dir():
                pool.extend(_images(folder))
        if not pool:
            raise FileNotFoundError(f"No source images found for class {cls}")
        # Deterministic order before seeded shuffle.
        pool = sorted(pool, key=lambda p: (p.name, str(p.parent)))
        rng.shuffle(pool)
        val_count = int(len(pool) * VALIDATION_FRACTION)
        val_files, train_files = pool[:val_count], pool[val_count:]

        for image_path in val_files:
            shutil.copy2(image_path, temp_dir / "val" / cls / image_path.name)
        for image_path in train_files:
            shutil.copy2(image_path, temp_dir / "train" / cls / image_path.name)

    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)
    temp_dir.rename(DATA_DIR)

    print("\nDataset prepared successfully:")
    for split in ("train", "val", "test"):
        counts = {cls: len(_images(DATA_DIR / split / cls))
                  for cls in ("NORMAL", "PNEUMONIA")}
        print(f"  {split:5s} | NORMAL={counts['NORMAL']:4d} | PNEUMONIA={counts['PNEUMONIA']:4d}")
    print(f"\nSaved to: {DATA_DIR}")
