"""
Findings
--------
- Augmented signs stay recognizable and keep their meaning.
- Brightness jitter multiplies pixel values, so it cannot recover very
  dark images; contrast enhancement (CLAHE) is tested separately.
- The per-image Python loop is slow (~20 s per epoch on an RTX 4060).

Outputs: augmentation_examples.png
"""

import matplotlib.pyplot as plt
import torch
from torchvision.transforms import v2

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
TRANSFORM = v2.Compose([
    v2.RandomAffine(degrees=15, translate=(2 / 32, 2 / 32), scale=(0.9, 1.1)),
    v2.ColorJitter(brightness=0.3, contrast=0.3),
])


# ---------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------
def augment_batch(xb):
    """Apply an independent random transformation to every image in a (N, 3, H, W) batch."""
    return torch.stack([TRANSFORM(x) for x in xb])


# ---------------------------------------------------------------
# Visualization (used once to create augmentation_examples.png)
# ---------------------------------------------------------------
if __name__ == "__main__":
    from cnn import to_tensors
    from data_utils import load_data

    torch.manual_seed(0)
    X_train, y_train, _, _, _ = load_data(size=32)
    X, _ = to_tensors(X_train[::5000][:5], y_train[::5000][:5])

    n_versions = 6
    fig, axes = plt.subplots(len(X), n_versions + 1, figsize=(2 * (n_versions + 1), 2 * len(X)))
    for row, image in enumerate(X):
        axes[row, 0].imshow(image.permute(1, 2, 0))
        axes[row, 0].set_title("Original", fontsize=9)
        for col in range(1, n_versions + 1):
            augmented = TRANSFORM(image).clamp(0, 1)
            axes[row, col].imshow(augmented.permute(1, 2, 0))
            axes[row, col].set_title(f"Augmented {col}", fontsize=9)
    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("augmentation_examples.png", dpi=150)
    plt.show()