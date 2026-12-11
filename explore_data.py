import numpy as np
import matplotlib.pyplot as plt
import torch
from collections import Counter
from PIL import Image
from torchvision.datasets import GTSRB

print("PyTorch version:", torch.__version__)
print("GPU available:", torch.cuda.is_available())

# Load the dataset

train_ds = GTSRB(root="data", split="train", download=True)
test_ds = GTSRB(root="data", split="test", download=True)

print("Training samples:", len(train_ds))
print("Test samples:", len(test_ds))

# Look at a single sample

image, label = train_ds[0]
print("Image type:", type(image))
print("Image size:", image.size)
print("Label:", label)

# Show the first image

# plt.imshow(image)
# plt.title(f"Label: {label}")
# plt.axis("off")
# plt.show()

# Find the first image of each class

first_index = {}
for i, (path, label) in enumerate(train_ds._samples):
    if label not in first_index:
        first_index[label] = i

# Draw them in a 6x8 grid

# fig, axes = plt.subplots(6, 8, figsize=(14, 11))
# for class_id, ax in enumerate(axes.flat):
#     ax.axis("off")
#     if class_id < 43:
#         image, label = train_ds[first_index[class_id]]
#         ax.imshow(image)
#         ax.set_title(f"Class {class_id}", fontsize=9)

# plt.tight_layout()
# plt.savefig("class_examples.png", dpi=150)
# plt.show()

# Count how many images each class has
train_counts = Counter(label for _, label in train_ds._samples)
test_counts = Counter(label for _, label in test_ds._samples)

classes = list(range(43))
train_values = [train_counts[c] for c in classes]
test_values = [test_counts[c] for c in classes]

# Bar chart
x = np.arange(43)
# plt.figure(figsize=(14, 5))
# plt.bar(x - 0.2, train_values, width=0.4, label="Train")
# plt.bar(x + 0.2, test_values, width=0.4, label="Test")
# plt.xticks(x)
# plt.xlabel("Class ID")
# plt.ylabel("Number of images")
# plt.title("GTSRB class distribution")
# plt.legend()
# plt.tight_layout()
# plt.savefig("class_distribution.png", dpi=150)
# plt.show()

# Rarest and most common classes
rarest = min(classes, key=lambda c: train_counts[c])
most_common = max(classes, key=lambda c: train_counts[c])
print("Rarest class:", rarest, "->", train_counts[rarest], "images")
print("Most common class:", most_common, "->", train_counts[most_common], "images")

# for c in sorted(classes, key=lambda c: train_counts[c]):
#     print(c, train_counts[c])

# Read the width and height of every training image
widths = []
heights = []
for path, _ in train_ds._samples:
    with Image.open(path) as img:
        w, h = img.size
    widths.append(w)
    heights.append(h)

widths = np.array(widths)
heights = np.array(heights)

print("Width : min", widths.min(), "max", widths.max(), "mean", round(widths.mean(), 1))
print("Height: min", heights.min(), "max", heights.max(), "mean", round(heights.mean(), 1))

# Histogram of image widths
plt.figure(figsize=(8, 4))
plt.hist(widths, bins=50)
plt.xlabel("Width (pixels)")
plt.ylabel("Number of images")
plt.title("Distribution of image widths")
plt.tight_layout()
plt.savefig("image_sizes.png", dpi=150)
plt.show()