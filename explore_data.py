import numpy as np
import matplotlib.pyplot as plt
import torch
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
plt.imshow(image)
plt.title(f"Label: {label}")
plt.axis("off")
plt.show()

# Find the first image of each class
first_index = {}
for i, (path, label) in enumerate(train_ds._samples):
    if label not in first_index:
        first_index[label] = i

# Draw them in a 6x8 grid
fig, axes = plt.subplots(6, 8, figsize=(14, 11))
for class_id, ax in enumerate(axes.flat):
    ax.axis("off")
    if class_id < 43:
        image, label = train_ds[first_index[class_id]]
        ax.imshow(image)
        ax.set_title(f"Class {class_id}", fontsize=9)

plt.tight_layout()
plt.savefig("class_examples.png", dpi=150)
plt.show()