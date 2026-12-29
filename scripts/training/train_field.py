"""Stage 2: fine-tunes the stage 1 lab model on field photos.

It picks up from the stage 1 best.pt (trained on lab images by train.py) and keeps training on the
field dataset that scripts/data_prep/build_field_dataset.py builds (field photos plus a small lab
top-up). That dataset lives in ../plant-field-training/dataset; set FIELD_DATA_DIR to point elsewhere.

Run it from the project folder with the virtual environment active:
    python scripts/training/train_field.py

The new model goes to <field folder>/runs/yolo11m_field_ft/weights/best.pt, so the app's model is left alone.
"""
import os
from pathlib import Path

import torch
from ultralytics import YOLO

PROJECT = Path(__file__).resolve().parents[2]
FIELD = Path(os.environ.get("FIELD_DATA_DIR", PROJECT.parent / "plant-field-training")).expanduser().resolve()
START_WEIGHTS = PROJECT / "runs/classify/crop_model_runs/yolo11m_staples_480_split70/weights/best.pt"
CLASSES = [
    "maize_common_rust", "maize_gray_leaf_spot", "maize_healthy", "maize_northern_leaf_blight",
    "potato_early_blight", "potato_healthy", "potato_late_blight",
    "rice_brown_spot", "rice_healthy", "rice_leaf_blast", "rice_neck_blast",
    "wheat_brown_rust", "wheat_healthy", "wheat_yellow_rust",
]


def main():
    device = "mps" if torch.backends.mps.is_available() else (0 if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Make sure the dataset has exactly the model's 14 classes in the same order. If it doesn't,
    # Ultralytics quietly rebuilds the output layer and the app's labels stop lining up.
    for split in ("train", "val"):
        found = sorted(p.name for p in (FIELD / "dataset" / split).iterdir() if p.is_dir())
        assert found == CLASSES, f"dataset/{split} classes differ from the model: {found}"
        empty = [c for c in CLASSES if not any((FIELD / "dataset" / split / c).iterdir())]
        assert not empty, f"dataset/{split} has empty class folders: {empty}"

    model = YOLO(str(START_WEIGHTS))
    names = [model.names[i] for i in range(len(model.names))]
    assert names == CLASSES, f"stage 1 model classes differ: {names}"

    model.train(
        data=str(FIELD / "dataset"),
        epochs=25,                 # fine-tuning doesn't need as many epochs as the first run
        patience=7,                # stop early if val accuracy is flat for 7 epochs
        imgsz=480,                 # must match the stage 1 model
        batch=16,
        device=device,
        workers=4,

        optimizer="AdamW",
        lr0=0.0002,                # lower than stage 1's 0.0005: adjust what it learned, don't overwrite it
        lrf=0.1,
        weight_decay=0.0005,
        warmup_epochs=1,
        cos_lr=True,
        dropout=0.1,

        # Same augmentation as stage 1, with a bit more colour jitter and erasing so the model
        # can't lean on the background or the lighting as a shortcut
        degrees=15.0, translate=0.05, scale=0.25, fliplr=0.5, flipud=0.5,
        hsv_h=0.015, hsv_s=0.4, hsv_v=0.3,
        auto_augment="randaugment", erasing=0.2,

        seed=42, deterministic=True, plots=True, save=True,
        project=str(FIELD / "runs"), name="yolo11m_field_ft", exist_ok=True, verbose=True,
    )

    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    print(f"\nNew model: {best}")
    print("To use it in the app, copy it to runs/classify/crop_model_runs/yolo11m_field_ft/weights/best.pt")
    print("and run: bash scripts/evaluation/evaluate_field_model.sh")


if __name__ == "__main__":
    main()
