"""
Exploration of the GTSRB dataset (full training set).

Shows one sample image per class, the class distribution and the
distribution of image sizes. Uses the annotation CSV files read by
preprocess.py, so no extra download is needed.

Findings
--------
- 39,209 training and 12,630 test images in 43 classes. These are the
  same official training and test sets as in the reference paper.
- Images are grouped in tracks of 30 frames of the same physical sign,
  so many training images are near-duplicates.
- Strong class imbalance: 210 to 2,250 training images per class
  (about 10x). Rarest: 20 km/h (0), dangerous curve left (19), go
  straight or left (37). Most common: 50 km/h (2) and 30 km/h (1).
  The test set has the same class proportions.
- Many images are dark, blurred or low-contrast.
- Image sizes range from 25 to about 240 pixels (mean ~50); most are
  30-40 pixels and roughly square. Decision: resize all images to 32x32.

Outputs: class_examples.png, class_distribution.png, image_sizes.png
"""

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from preprocess import read_test_annotations, read_train_annotations


# ---------------------------------------------------------------
# Plots
# ---------------------------------------------------------------

def show_class_examples(train_df):
    """Show the first training image of every class in a 6x8 grid."""
    first_rows = train_df.groupby("ClassId").first()
    fig, axes = plt.subplots(6, 8, figsize=(14, 11))
    for class_id, ax in enumerate(axes.flat):
        ax.axis("off")
        if class_id < 43:
            with Image.open(first_rows.loc[class_id, "Path"]) as img:
                ax.imshow(img.convert("RGB"))
            ax.set_title(f"Class {class_id}", fontsize=9)
    plt.tight_layout()
    plt.savefig("results/class_examples.png", dpi=150)
    plt.show()


def show_class_distribution(train_counts, test_counts):
    """Bar chart of the number of training and test images per class."""
    x = np.arange(43)
    plt.figure(figsize=(14, 5))
    plt.bar(x - 0.2, train_counts, width=0.4, label="Train")
    plt.bar(x + 0.2, test_counts, width=0.4, label="Test")
    plt.xticks(x)
    plt.xlabel("Class ID")
    plt.ylabel("Number of images")
    plt.title("GTSRB class distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/class_distribution.png", dpi=150)
    plt.show()


def show_image_sizes(widths):
    """Histogram of image widths."""
    plt.figure(figsize=(8, 4))
    plt.hist(widths, bins=50)
    plt.xlabel("Width (pixels)")
    plt.ylabel("Number of images")
    plt.title("Distribution of image widths")
    plt.tight_layout()
    plt.savefig("results/image_sizes.png", dpi=150)
    plt.show()


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------

if __name__ == "__main__":
    train_df = read_train_annotations()
    test_df = read_test_annotations()
    print("Training samples:", len(train_df))
    print("Test samples:", len(test_df))

    # Images per class (index = class ID)
    train_counts = train_df["ClassId"].value_counts().sort_index()
    test_counts = test_df["ClassId"].value_counts().sort_index()
    print("Rarest classes:", train_counts.nsmallest(3).to_dict())
    print("Most common classes:", train_counts.nlargest(3).to_dict())

    # Image sizes (width and height are already in the CSV files)
    widths, heights = train_df["Width"], train_df["Height"]
    print("Width : min", widths.min(), "max", widths.max(), "mean", round(widths.mean(), 1))
    print("Height: min", heights.min(), "max", heights.max(), "mean", round(heights.mean(), 1))

    show_class_examples(train_df)
    show_class_distribution(train_counts, test_counts)
    show_image_sizes(widths)