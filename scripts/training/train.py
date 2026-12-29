import torch
from pathlib import Path
from ultralytics import YOLO


def train_crop_model():
    # Use the Apple GPU if there is one, then CUDA, and fall back to the CPU
    if torch.backends.mps.is_available():
        device = "mps"
        print("🚀 Using Apple Silicon MPS Acceleration")
    elif torch.cuda.is_available():
        device = 0
        print("🚀 Using NVIDIA CUDA GPU Acceleration")
    else:
        device = "cpu"
        print("⚠️ Using CPU. Training will be slow")

    # Start from the ImageNet-pretrained YOLO11m classifier rather than random weights
    print("📥 Loading YOLO11m classification model...")
    model = YOLO("models/yolo11m-cls.pt")

    # Train it on our 14 plant disease classes
    print("🏋️ Starting model training...")

    results = model.train(
        data="data/processed",                    # the cleaned, deduplicated 70/15/15 split from split_dataset.py
        epochs=40,                         # upper limit; the old 20-epoch run was still getting better when it stopped
        patience=10,                       # give up early if val accuracy hasn't improved in 10 epochs
        imgsz=480,                         # bigger than the usual 224 so small lesions and rust pustules don't get lost
        batch=16,                          # 16 images per weight update
        device=device,                     # whatever was picked above
        workers=4,                         # image loading in parallel so the GPU isn't left waiting

        optimizer="AdamW",                 # behaves well when fine-tuning pretrained weights
        lr0=0.0005,                        # kept low so we nudge the pretrained weights instead of wrecking them
        lrf=0.1,                           # ends at 10% of lr0
        weight_decay=0.0005,               # a little regularisation against overfitting
        warmup_epochs=2,                   # ramp the learning rate up over the first 2 epochs
        cos_lr=True,                       # then ease it down along a cosine curve
        dropout=0.1,                       # a bit of dropout in the head, again against overfitting

        degrees=15.0,                      # leaves aren't always photographed straight, so rotate up to 15°
        translate=0.05,                    # shift up to 5% either way
        scale=0.15,                        # zoom in or out up to 15%
        fliplr=0.5,                        # a leaf flipped left-right is still the same disease
        flipud=0.5,                        # same for upside down
        hsv_h=0.01,                        # only tiny hue shifts, since colour is how you tell rusts and blights apart
        hsv_s=0.30,                        # different phone cameras saturate colours differently
        hsv_v=0.20,                        # and the light in a field changes a lot
        auto_augment="randaugment",        # extra random transforms on top of the ones above
        erasing=0.10,                      # blank out small patches so it can't rely on one spot of the leaf

        seed=42,                           # fixed seed so runs can be compared
        deterministic=True,                # as repeatable as the hardware allows, for the dissertation comparisons
        plots=True,                        # accuracy, loss and confusion-matrix plots
        save=True,                         # keep best.pt and last.pt
        project="crop_model_runs",         # all runs go under here
        name="yolo11m_staples_480_split70",  # a new name, so the earlier model doesn't get overwritten
        exist_ok=True,                     # rerunning reuses the same folder instead of making name2, name3...
        verbose=True                       # show the full progress in the terminal
    )

    # Where Ultralytics saved the best checkpoint
    best_model_path = Path(model.trainer.save_dir) / "weights" / "best.pt"

    print("✅ Training completed successfully!")
    print(f"✅ Training results saved to: {results.save_dir}")
    print(f"✅ Best model saved at: {best_model_path}")

    # One final check on the test split. Training never saw it, so this is the honest number.
    print("🧪 Evaluating the best model on the test set...")
    test_model = YOLO(str(best_model_path))
    test_metrics = test_model.val(
        data="data/processed",
        split="test",
        imgsz=480,
        batch=16,
        device=device,
        plots=True,
        project="crop_model_runs",
        name="yolo11m_staples_480_split70_test",
        exist_ok=True,
    )
    print(f"✅ Test top-1 accuracy: {test_metrics.top1:.4f}")
    print(f"✅ Test top-5 accuracy: {test_metrics.top5:.4f}")


if __name__ == "__main__":
    train_crop_model()