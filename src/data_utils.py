"""
Data loading utilities for the GTSRB project.

Loads the preprocessed .npz file and splits the training data into
train and validation sets by track, so that images of the same
physical sign never appear in both sets.

Findings
--------
- Split: 21,300 train / 5,340 validation / 12,630 test.
- No shared tracks between train and validation; all 43 classes appear
  in both sets.
- A random (non-track) split would leak near-duplicate frames into the
  validation set and give over-optimistic validation accuracy.
"""

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------

DATA_DIR = "data/gtsrb"


# ---------------------------------------------------------------
# Loading and splitting
# ---------------------------------------------------------------

def load_npz(path):
    """Load a dataset file. Returns X_train, y_train, tracks_train, X_test, y_test."""
    data = np.load(path)
    return (
        data["X_train"], data["y_train"], data["tracks_train"],
        data["X_test"], data["y_test"],
    )

def load_data(size=32):
    """Load the preprocessed images of the given size."""
    return load_npz(f"{DATA_DIR}/gtsrb_{size}x{size}.npz")


def load_hog_features():
    """Load the HOG features computed by hog_features.py."""
    return load_npz(f"{DATA_DIR}/hog1_features.npz")


def train_val_split(X, y, tracks, n_folds=5, seed=0):
    """Split into train (80%) and validation (20%) without sharing tracks, keeping class ratios."""
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    train_idx, val_idx = next(splitter.split(X, y, groups=tracks))
    return (
        X[train_idx], y[train_idx], X[val_idx], y[val_idx],
        tracks[train_idx], tracks[val_idx],
    )


# ---------------------------------------------------------------
# Quick check (runs only with: python data_utils.py)
# ---------------------------------------------------------------

if __name__ == "__main__":
    X_train, y_train, tracks_train, X_test, y_test = load_data()
    X_tr, y_tr, X_val, y_val, tracks_tr, tracks_val = train_val_split(X_train, y_train, tracks_train)

    print("Train:", X_tr.shape, "Validation:", X_val.shape, "Test:", X_test.shape)
    print("Shared tracks between train and validation:",
          len(set(tracks_tr) & set(tracks_val)))
    print("Classes in train:", len(np.unique(y_tr)),
          "Classes in validation:", len(np.unique(y_val)))