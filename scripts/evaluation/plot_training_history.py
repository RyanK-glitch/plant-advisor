import os
import pandas as pd
import matplotlib.pyplot as plt

# The results.csv Ultralytics writes during training
results_file = "runs/classify/crop_model_runs/yolo11m_staples_480_split70/results.csv"

# Where the charts end up
output_dir = "reports/figures"

# Bail out if the run hasn't written results.csv yet (or the path above is wrong)
if not os.path.exists(results_file):
    print(f"❌ File not found: {results_file}")
    exit()

# One row per epoch
data = pd.read_csv(results_file)

# Ultralytics pads the column names with spaces, so trim them
data.columns = data.columns.str.strip()

# Make the output folder if it isn't there yet
os.makedirs(output_dir, exist_ok=True)

# Loss curves first. If val loss climbs while train loss keeps falling, it's overfitting.
plt.figure(figsize=(10, 6))

if "train/loss" in data.columns:
    plt.plot(data["epoch"], data["train/loss"], label="Training Loss")

if "val/loss" in data.columns:
    plt.plot(data["epoch"], data["val/loss"], label="Validation Loss")

plt.title("YOLO11m Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

# 300 dpi so it prints cleanly in the dissertation
plt.savefig(
    "reports/figures/training_loss.png",
    dpi=300
)

plt.show()


# Then top-1 accuracy on val, if this run logged it
if "metrics/accuracy_top1" in data.columns:
    plt.figure(figsize=(10, 6))

    plt.plot(
        data["epoch"],
        data["metrics/accuracy_top1"],
        label="Top-1 Accuracy"
    )

    plt.title("YOLO11m Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Same resolution as the loss chart
    plt.savefig(
        "reports/figures/training_accuracy.png",
        dpi=300
    )

    plt.show()

print("✅ Training history charts saved in reports/figures.")