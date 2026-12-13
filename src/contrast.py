"""
Contrast enhancement with CLAHE (Contrast Limited Adaptive Histogram
Equalization).

CLAHE is applied only to the lightness channel (L) of the LAB colour
space, so dark images become brighter while colours are preserved.

Findings
--------
- Dark images (mean brightness < 50) become clearly readable: digits
  and red borders appear. Bright images change only slightly.
- Colours are preserved because only the L channel is modified.
- Mean brightness of the training set: ? (original) -> ? (CLAHE).

Outputs: clahe_examples.png
"""

import cv2
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
CLIP_LIMIT = 2.0
TILE_GRID = (4, 4)  # a 32x32 image is split into 4x4 tiles of 8x8 pixels

CLAHE = cv2.createCLAHE(clipLimit=CLIP_LIMIT, tileGridSize=TILE_GRID)


# ---------------------------------------------------------------
# Contrast enhancement
# ---------------------------------------------------------------
def apply_clahe(images):
    """Apply CLAHE to the lightness channel of every image in a (N, H, W, 3) uint8 RGB array."""
    result = np.empty_like(images)
    for i, img in enumerate(images):
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = CLAHE.apply(lab[:, :, 0])
        result[i] = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return result


# ---------------------------------------------------------------
# Visualization (used once to create clahe_examples.png)
# ---------------------------------------------------------------
if __name__ == "__main__":
    from data_utils import load_data

    X_train, _, _, _, _ = load_data(size=32)
    X_clahe = apply_clahe(X_train)

    brightness = X_train.mean(axis=(1, 2, 3))
    print(f"Mean brightness - original: {brightness.mean():.1f}, "
          f"CLAHE: {X_clahe.mean():.1f}")

    # Pick images from dark to bright (1st to 99th percentile of brightness)
    percentiles = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99]
    order = np.argsort(brightness)
    indices = [order[int(p * len(order))] for p in percentiles]

    fig, axes = plt.subplots(2, len(indices), figsize=(2 * len(indices), 4.5))
    for col, i in enumerate(indices):
        axes[0, col].imshow(X_train[i])
        axes[0, col].set_title(f"Original ({brightness[i]:.0f})", fontsize=9)
        axes[1, col].imshow(X_clahe[i])
        axes[1, col].set_title("CLAHE", fontsize=9)
    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("results/clahe_examples.png", dpi=150)
    plt.show()