"""
HOG feature extraction with the "HOG 1" settings of the reference paper.

40x40 colour images, cells of 5x5 pixels, blocks of 2x2 cells,
8 unsigned orientations -> feature vectors of length 1568.

Findings
--------
- Feature vector length 1568, as in the paper. Extraction takes ~35 s
  for all 51,839 images.
- Block normalization makes the features robust to illumination:
  very dark images still show clear edge structure in the HOG
  visualization.

Outputs: data/gtsrb/hog1_features.npz, hog_examples.png
"""

import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import hog
from tqdm import tqdm

from data_utils import DATA_DIR, load_data

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
HOG_PARAMS = dict(
    orientations=8,
    pixels_per_cell=(5, 5),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
)
OUTPUT_PATH = f"{DATA_DIR}/hog1_features.npz"


# ---------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------
def compute_hog(images):
    """Compute HOG features for every image. Returns an array of shape (N, 1568)."""
    features = [hog(img, channel_axis=-1, **HOG_PARAMS) for img in tqdm(images)]
    return np.array(features, dtype=np.float32)


# ---------------------------------------------------------------
# Visualization (used once to create hog_examples.png)
# ---------------------------------------------------------------
def show_hog_examples(images, labels, n=5, seed=0):
    """Show a few images next to their HOG visualizations."""
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(images), size=n, replace=False)

    fig, axes = plt.subplots(2, n, figsize=(2.5 * n, 5))
    for col, i in enumerate(indices):
        _, hog_image = hog(images[i], channel_axis=-1, visualize=True, **HOG_PARAMS)
        axes[0, col].imshow(images[i])
        axes[0, col].set_title(f"Class {labels[i]}")
        axes[1, col].imshow(hog_image, cmap="gray")
        axes[1, col].set_title("HOG")
        axes[0, col].axis("off")
        axes[1, col].axis("off")

    plt.tight_layout()
    plt.savefig("results/hog_examples.png", dpi=150)
    plt.show()


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
if __name__ == "__main__":
    X_train, y_train, tracks_train, X_test, y_test = load_data(size=40)

    show_hog_examples(X_train, y_train)

    F_train = compute_hog(X_train)
    F_test = compute_hog(X_test)
    print("HOG features - train:", F_train.shape, "test:", F_test.shape)

    np.savez_compressed(
        OUTPUT_PATH,
        X_train=F_train, y_train=y_train, tracks_train=tracks_train,
        X_test=F_test, y_test=y_test,
    )
    print("Saved to", OUTPUT_PATH)