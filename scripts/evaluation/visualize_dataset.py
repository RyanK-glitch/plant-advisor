import os
import matplotlib.pyplot as plt

# The two splits we're comparing
train_dir = "data/processed/train"
val_dir = "data/processed/val"

# Where the chart gets saved
output_dir = "reports/figures"

# Anything with one of these extensions counts as an image
image_extensions = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
)


def count_images(folder_path):
    # class name -> number of images
    class_counts = {}

    # A missing split just gives empty counts rather than crashing
    if not os.path.exists(folder_path):
        print(f"❌ Folder not found: {folder_path}")
        return class_counts

    # Each class has its own folder
    for class_name in sorted(os.listdir(folder_path)):
        class_path = os.path.join(folder_path, class_name)

        # skip stray files like .DS_Store
        if not os.path.isdir(class_path):
            continue

        # Only count real images, not whatever else ended up in there
        image_count = len([
            file_name
            for file_name in os.listdir(class_path)
            if file_name.lower().endswith(image_extensions)
        ])

        class_counts[class_name] = image_count

    return class_counts


# Make the output folder if it isn't there yet
os.makedirs(output_dir, exist_ok=True)

print("📊 Analyzing dataset distribution...")

# Count both splits
train_counts = count_images(train_dir)

val_counts = count_images(val_dir)

# Take the union, in case a class is only in one of the splits
classes = sorted(
    set(train_counts.keys()) |
    set(val_counts.keys())
)

# Nothing found at all, so there's nothing to plot
if not classes:
    print("❌ No dataset classes were found.")
    exit()

# Line the counts up with the class order, using 0 where a split has no folder for that class
train_values = [
    train_counts.get(class_name, 0)
    for class_name in classes
]

val_values = [
    val_counts.get(class_name, 0)
    for class_name in classes
]

# Totals
total_train = sum(train_values)
total_val = sum(val_values)
total_images = total_train + total_val

# Print a quick table so we can check the numbers without opening the chart
print("\nDataset Distribution")
print("-" * 75)

for class_name, train_count, val_count in zip(
    classes,
    train_values,
    val_values
):
    class_total = train_count + val_count

    print(
        f"{class_name:<35} "
        f"Train: {train_count:<6} "
        f"Val: {val_count:<6} "
        f"Total: {class_total}"
    )

print("-" * 75)

print(f"Total Training Images:   {total_train}")
print(f"Total Validation Images: {total_val}")
print(f"Total Dataset Images:    {total_images}")
print(f"Total Classes:           {len(classes)}")

# What share of the data each split holds
if total_images > 0:
    train_percentage = (total_train / total_images) * 100
    val_percentage = (total_val / total_images) * 100

    print(f"Training Percentage:     {train_percentage:.2f}%")
    print(f"Validation Percentage:   {val_percentage:.2f}%")

# Train and val bars sit side by side for each class
x_positions = list(range(len(classes)))
bar_width = 0.4

# Wide figure, since there are 14 class names along the bottom
plt.figure(figsize=(15, 8))

# Train bars
plt.bar(
    [
        x - bar_width / 2
        for x in x_positions
    ],
    train_values,
    width=bar_width,
    label="Training"
)

# Val bars
plt.bar(
    [
        x + bar_width / 2
        for x in x_positions
    ],
    val_values,
    width=bar_width,
    label="Validation"
)

# Title and axis labels
plt.title(
    "Plant Disease Dataset Distribution",
    fontsize=16
)

plt.xlabel(
    "Disease Classes",
    fontsize=12
)

plt.ylabel(
    "Number of Images",
    fontsize=12
)

# Class names are long, so tilt them
plt.xticks(
    x_positions,
    classes,
    rotation=45,
    ha="right"
)

# Legend so it's clear which bar is which
plt.legend()

# Light horizontal lines make the counts easier to read off
plt.grid(
    axis="y",
    alpha=0.3
)

# Otherwise the tilted labels get cut off
plt.tight_layout()

# Save it, then show it
output_path = os.path.join(
    output_dir,
    "dataset_distribution.png"
)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print(
    f"\n✅ Dataset distribution chart saved to "
    f"'{output_path}'."
)