"""Checks a trained YOLO classifier against the held-out test split.

You get accuracy, per-class precision/recall/F1, macro and weighted averages, a confusion
matrix, and a list of every image it got wrong.

Usage (from the project folder, with the venv active):
    python scripts/evaluation/evaluate_model.py
    python scripts/evaluation/evaluate_model.py --weights runs/classify/crop_model_runs/yolo11m_staples_480_split70/weights/best.pt
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from ultralytics import YOLO

PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = PROJECT_DIR / "runs/classify/crop_model_runs/yolo11m_staples_480_split70/weights/best.pt"
DEFAULT_TEST_DIR = PROJECT_DIR / "data/processed/test"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def canonical(label):
    # Same clean-up as parse_prediction() in src/labels.py, so a raw model label like
    # "corn__maize__common_rust_" lines up with a test folder like "maize_common_rust"
    parts = [part for part in re.split(r"_+", label.lower().strip()) if part]
    original_crop = parts.pop(0)
    crop = "maize" if original_crop == "corn" else original_crop
    while parts and parts[0] in {original_crop, crop}:
        parts.pop(0)
    condition = "_".join(parts)
    if crop == "rice" and condition in {"blast", "rice_blast"}:
        condition = "leaf_blast"
    return f"{crop}_{condition}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--test-dir", default=str(DEFAULT_TEST_DIR))
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    weights, test_dir = Path(args.weights), Path(args.test_dir)
    run_name = weights.parent.parent.name
    out_dir = PROJECT_DIR / "reports" / f"evaluation_{run_name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Gather the test images. Whatever folder an image is in is its true class.
    images, y_true = [], []
    for class_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        for image in sorted(class_dir.iterdir()):
            if image.suffix.lower() in IMAGE_SUFFIXES:
                images.append(str(image))
                y_true.append(canonical(class_dir.name))
    print(f"Model: {weights}\nTest images: {len(images)} in {len(set(y_true))} classes")

    model = YOLO(str(weights))
    imgsz = model.overrides.get("imgsz", 480)

    y_pred = []
    for start in range(0, len(images), args.batch):
        for result in model.predict(images[start:start + args.batch], imgsz=imgsz, verbose=False):
            y_pred.append(canonical(result.names[result.probs.top1]))
        print(f"  predicted {len(y_pred)}/{len(images)}", end="\r")
    print()

    labels = sorted(set(y_true) | set(y_pred))

    # The overall numbers, then a breakdown per class
    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, labels=labels, digits=4, zero_division=0)
    report_df = pd.DataFrame(
        classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    ).T
    report_df.to_csv(out_dir / "classification_report.csv")

    print(f"\nAccuracy: {accuracy:.4f}\n")
    print(report)

    # Normalise each row of the confusion matrix, so the diagonal reads as that class's recall
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    normalised = matrix / matrix.sum(axis=1, keepdims=True).clip(min=1)
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(out_dir / "confusion_matrix.csv")

    fig, ax = plt.subplots(figsize=(12, 10))
    ax.imshow(normalised, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if matrix[i, j]:
                ax.text(j, i, f"{normalised[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if normalised[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"Test-set confusion matrix (row-normalised) - accuracy {accuracy:.2%}")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=200)

    # Save every mistake so we can go through them for the error analysis
    errors = pd.DataFrame({"image": images, "true": y_true, "predicted": y_pred})
    errors = errors[errors.true != errors.predicted]
    errors.to_csv(out_dir / "misclassified.csv", index=False)

    print(f"Misclassified: {len(errors)} of {len(images)}")
    print(f"Saved report, confusion matrix and error list to {out_dir}")


if __name__ == "__main__":
    main()
