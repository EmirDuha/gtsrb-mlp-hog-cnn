"""
Data augmentation for 32x32 traffic sign images.

Small random rotations, shifts, scaling and brightness/contrast changes,
similar to the jittering used by Sermanet & LeCun in the reference paper.
Horizontal flips are NOT used: they would turn e.g. "keep left" into
"keep right" and change the class.

Findings
--------
- Augmented signs stay recognizable and keep their meaning.
- Brightness jitter multiplies pixel values, so it cannot recover very
  dark images; contrast enhancement (CLAHE) is tested separately.
- The first version applied torchvision transforms image by image in a
  Python loop (~20 s per epoch). The final version builds one affine
  matrix per image and transforms the whole batch at once with
  affine_grid/grid_sample on the GPU.

Outputs: augmentation_examples.png
"""

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------
# Settings (similar to Sermanet & LeCun)
# ---------------------------------------------------------------
MAX_ANGLE = 15            # degrees
MAX_SHIFT = 2             # pixels
SCALE_RANGE = (0.9, 1.1)
BRIGHTNESS = 0.3          # brightness factor in [0.7, 1.3]
CONTRAST = 0.3            # contrast factor in [0.7, 1.3]


# ---------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------
def uniform(n, low, high, device):
    """n random numbers drawn uniformly from [low, high]."""
    return torch.empty(n, device=device).uniform_(low, high)


def augment_batch(xb):
    """Apply an independent random transformation to every image in a (N, 3, H, W) batch."""
    n, _, h, w = xb.shape
    dev = xb.device

    # Random rotation, scale and shift for every image
    angle = torch.deg2rad(uniform(n, -MAX_ANGLE, MAX_ANGLE, dev))
    scale = uniform(n, *SCALE_RANGE, dev)
    tx = uniform(n, -MAX_SHIFT, MAX_SHIFT, dev) * 2 / w  # grid coordinates are in [-1, 1]
    ty = uniform(n, -MAX_SHIFT, MAX_SHIFT, dev) * 2 / h

    # Affine matrices (N, 2, 3): rotation and scale on the left, shift on the right
    cos = torch.cos(angle) / scale
    sin = torch.sin(angle) / scale
    theta = torch.stack([
        torch.stack([cos, -sin, tx], dim=1),
        torch.stack([sin, cos, ty], dim=1),
    ], dim=1)

    grid = F.affine_grid(theta, xb.shape, align_corners=False)
    out = F.grid_sample(xb, grid, align_corners=False)

    # Random brightness and contrast for every image
    b = uniform(n, 1 - BRIGHTNESS, 1 + BRIGHTNESS, dev).view(n, 1, 1, 1)
    c = uniform(n, 1 - CONTRAST, 1 + CONTRAST, dev).view(n, 1, 1, 1)
    out = out * b
    mean = out.mean(dim=(1, 2, 3), keepdim=True)
    out = (out - mean) * c + mean

    return out.clamp(0, 1)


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
        versions = augment_batch(image.unsqueeze(0).repeat(n_versions, 1, 1, 1))
        axes[row, 0].imshow(image.permute(1, 2, 0))
        axes[row, 0].set_title("Original", fontsize=9)
        for col, augmented in enumerate(versions, start=1):
            axes[row, col].imshow(augmented.permute(1, 2, 0))
            axes[row, col].set_title(f"Augmented {col}", fontsize=9)
    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("results/augmentation_examples.png", dpi=150)
    plt.show()