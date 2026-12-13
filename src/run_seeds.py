"""
Repeat every experiment with several random seeds and report the mean
and standard deviation of validation and test accuracy.

Results are saved after every run to results/results_seeds.csv, and the
summary table to results/results_summary.csv.

Results (3 seeds, mean ± std in %)
----------------------------------
                         validation     test
mlp_raw                  88.27 ± 0.39   86.71 ± 0.02
mlp_hog                  93.43 ± 0.42   93.04 ± 0.09
cnn                      94.08 ± 1.74   93.63 ± 1.02
cnn_clahe                95.87 ± 0.25   95.54 ± 0.39
cnn_augmented            96.90 ± 0.65   96.25 ± 0.74
cnn_clahe_augmented      97.41 ± 0.37   96.91 ± 0.56

- Seed 0 reproduces the earlier MLP results exactly; CNN results differ
  slightly because some cuDNN convolution algorithms are not
  deterministic.
- The plain CNN is not clearly better than HOG + MLP (difference smaller
  than its std) and is much less stable across seeds.
- CLAHE: +1.9 points without augmentation and reduces the variance
  strongly (validation std 1.74 -> 0.25). On top of augmentation:
  +0.7 test / +0.5 validation, consistent but of the same size as the
  std. Single runs had suggested no gain.
- Data augmentation gives the largest gain (+2.6 points over the plain CNN).
- Best model (CNN + CLAHE + augmentation): 96.91 ± 0.56%, above all
  classical methods in the paper, 1.4 points below Sermanet's CNN.
"""

import numpy as np
import pandas as pd

import cnn
import mlp_hog
import mlp_raw
from augmentation import augment_batch
from contrast import apply_clahe
from data_utils import load_data, load_hog_features, train_val_split
from evaluation import predict
from training import device, fit, make_loader, set_seed

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
SEEDS = [0, 1, 2]
BATCH_SIZE = 128
EPOCHS = 30
LEARNING_RATE = 1e-3

# name: (input, model, use CLAHE, use augmentation)
EXPERIMENTS = {
    "mlp_raw":             ("pixels", "mlp", False, False),
    "mlp_hog":             ("hog",    "mlp", False, False),
    "cnn":                 ("pixels", "cnn", False, False),
    "cnn_clahe":           ("pixels", "cnn", True,  False),
    "cnn_augmented":       ("pixels", "cnn", False, True),
    "cnn_clahe_augmented": ("pixels", "cnn", True,  True),
}


# ---------------------------------------------------------------
# Data and model for one experiment
# ---------------------------------------------------------------
def load_splits(input_type, use_clahe):
    """Load the data, optionally apply CLAHE, and split by track. Returns (train, val, test) pairs."""
    if input_type == "hog":
        X_train, y_train, tracks, X_test, y_test = load_hog_features()
    else:
        X_train, y_train, tracks, X_test, y_test = load_data(size=32)
        if use_clahe:
            X_train, X_test = apply_clahe(X_train), apply_clahe(X_test)

    X_tr, y_tr, X_val, y_val, _, _ = train_val_split(X_train, y_train, tracks)
    if input_type == "hog":
        X_tr, X_val, X_test = mlp_hog.standardize(X_tr, X_val, X_test)
    return (X_tr, y_tr), (X_val, y_val), (X_test, y_test)


def make_loaders(input_type, model_type, splits):
    """Convert the splits to tensors in the format each model expects and wrap them in loaders."""
    if input_type == "hog":
        to_tensors = mlp_hog.to_tensors
    elif model_type == "mlp":
        to_tensors = mlp_raw.to_tensors
    else:
        to_tensors = cnn.to_tensors

    train, val, test = splits
    return (
        make_loader(*to_tensors(*train), BATCH_SIZE, shuffle=True),
        make_loader(*to_tensors(*val), 512),
        make_loader(*to_tensors(*test), 512),
    )


def build_model(model_type, input_size):
    """Create a new, randomly initialized model."""
    model = mlp_raw.MLP(input_size) if model_type == "mlp" else cnn.CNN()
    return model.to(device)


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
if __name__ == "__main__":
    print("Device:", device)
    rows = []

    for name, (input_type, model_type, use_clahe, use_augment) in EXPERIMENTS.items():
        # Data is prepared once per experiment and reused for every seed
        splits = load_splits(input_type, use_clahe)
        train_loader, val_loader, test_loader = make_loaders(input_type, model_type, splits)
        input_size = int(np.prod(splits[0][0].shape[1:]))
        augment = augment_batch if use_augment else None

        for seed in SEEDS:
            set_seed(seed)
            model = build_model(model_type, input_size)
            history = fit(model, train_loader, val_loader, EPOCHS, LEARNING_RATE,
                          augment=augment, verbose=False)

            y_true, y_pred = predict(model, test_loader, device)
            val_acc = max(history["val_acc"])
            test_acc = (y_true == y_pred).mean()
            print(f"{name:<22} seed {seed} | val {val_acc:.4f} | test {test_acc:.4f}")

            rows.append({"experiment": name, "seed": seed, "val_acc": val_acc, "test_acc": test_acc})
            pd.DataFrame(rows).to_csv("results/results_seeds.csv", index=False)

    # Summary: mean and standard deviation over seeds (in %)
    df = pd.DataFrame(rows)
    summary = df.groupby("experiment", sort=False)[["val_acc", "test_acc"]].agg(["mean", "std"]) * 100
    summary = summary.round(2)
    print("\n", summary)
    summary.to_csv("results/results_summary.csv")