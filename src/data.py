"""Image loading and preprocessing shared by all four models."""
from pathlib import Path
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from config import IMAGE_SIZE, BATCH_SIZE, RANDOM_SEED

def make_generators(data_dir: Path, model_type: str, batch_size: int = BATCH_SIZE):
    data_dir = Path(data_dir)
    required = [
        data_dir / split / class_name
        for split in ("train", "val", "test")
        for class_name in ("NORMAL", "PNEUMONIA")
    ]
    missing = [str(p) for p in required if not p.is_dir()]
    if missing:
        raise FileNotFoundError(
            "Dataset folders are missing. Run `python prepare_data.py` first.\n"
            + "\n".join(missing)
        )

    # EfficientNetB0 in tf.keras includes its own input rescaling layer and expects
    # pixel values in [0, 255]. Scratch CNNs use explicit [0, 1] rescaling.
    if model_type == "efficientnet":
        rescale = None
    elif model_type == "scratch":
        rescale = 1.0 / 255.0
    else:
        raise ValueError("model_type must be 'scratch' or 'efficientnet'")

    train_datagen = ImageDataGenerator(
        rescale=rescale,
        rotation_range=15,
        zoom_range=0.15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        fill_mode="nearest",
    )
    evaluation_datagen = ImageDataGenerator(rescale=rescale)

    common = dict(
        target_size=IMAGE_SIZE,
        batch_size=batch_size,
        class_mode="binary",
        classes=["NORMAL", "PNEUMONIA"],
    )
    train_gen = train_datagen.flow_from_directory(
        data_dir / "train", shuffle=True, seed=RANDOM_SEED, **common
    )
    val_gen = evaluation_datagen.flow_from_directory(
        data_dir / "val", shuffle=False, **common
    )
    test_gen = evaluation_datagen.flow_from_directory(
        data_dir / "test", shuffle=False, **common
    )

    expected_mapping = {"NORMAL": 0, "PNEUMONIA": 1}
    if train_gen.class_indices != expected_mapping:
        raise RuntimeError(
            f"Unexpected class mapping: {train_gen.class_indices}; "
            f"expected {expected_mapping}"
        )
    if val_gen.class_indices != expected_mapping or test_gen.class_indices != expected_mapping:
        raise RuntimeError("Train/validation/test class mappings are inconsistent.")

    print("\nDataset summary")
    print(f"  Train: {train_gen.samples} images")
    print(f"  Val:   {val_gen.samples} images")
    print(f"  Test:  {test_gen.samples} images")
    print(f"  Classes: {train_gen.class_indices}")
    return train_gen, val_gen, test_gen
