"""
MLP trained on HOG features (HOG 1 settings of the reference paper).

Same network and training settings as mlp_raw.py; only the input
changes: 1568 HOG values instead of 3072 raw pixels
(1568 -> 512 -> 256 -> 43, 945,707 parameters).

Results (seed 0)
----------------
- Best validation accuracy: 96.0%   Test accuracy: 93.1%
- 4.4 points better than raw pixels with the same network. Slightly
  above the paper's LDA (HOG 1, 93.18%) over 3 seeds (93.25%), and
  1.7 points above our own LDA on the same features and data.
- Strong overfitting: train accuracy is above 99% after 3 epochs.
  Validation accuracy stays at 94-96% while the validation loss rises
  from 0.20 to 0.75: the network becomes over-confident on the images
  it gets wrong. Best-epoch selection (epoch 17) avoids using the
  overfitted weights.
- Worst classes: road narrows on the right (51%), ice/snow (58%),
  end of all speed and passing limits (58%), double curve (72%),
  end of no passing 3.5t (72%). HOG uses only edge orientations and
  ignores colour, so grey "end of" signs are confused with signs of the
  same shape.
- Remaining confusions are speed limits (60 -> 80: 32, 100 -> 120: 22,
  30 -> 80: 21, 80 -> 50: 21).
- HOG is robust to small shifts and lighting changes by design, so the
  same MLP learns much more from HOG features than from raw pixels.

Outputs: mlp_hog_curves.png, mlp_hog_confusion_matrix.png
"""

import torch

from data_utils import load_hog_features, train_val_split
from evaluation import predict, report
from mlp_raw import MLP
from training import device, fit, make_loader, plot_history, set_seed

# ---------------------------------------------------------------
# Settings (same as mlp_raw.py)
# ---------------------------------------------------------------
SEED = 0
BATCH_SIZE = 128
EPOCHS = 30
LEARNING_RATE = 1e-3


# ---------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------
def standardize(F_tr, F_val, F_test):
    """Scale every feature to zero mean and unit variance using training statistics only."""
    mean = F_tr.mean(axis=0)
    std = F_tr.std(axis=0) + 1e-8
    return (F_tr - mean) / std, (F_val - mean) / std, (F_test - mean) / std


def to_tensors(F, y):
    """Convert features and labels to PyTorch tensors."""
    return torch.tensor(F, dtype=torch.float32), torch.tensor(y, dtype=torch.long)


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
if __name__ == "__main__":
    print("Device:", device)

    # Data
    F_train, y_train, tracks_train, F_test, y_test = load_hog_features()
    F_tr, y_tr, F_val, y_val, _, _ = train_val_split(F_train, y_train, tracks_train)
    F_tr, F_val, F_test = standardize(F_tr, F_val, F_test)
    train_loader = make_loader(*to_tensors(F_tr, y_tr), BATCH_SIZE, shuffle=True)
    val_loader = make_loader(*to_tensors(F_val, y_val), 512)
    test_loader = make_loader(*to_tensors(F_test, y_test), 512)

    # Model and training
    set_seed(SEED)
    model = MLP(input_size=F_tr.shape[1]).to(device)
    print("Number of parameters:", sum(p.numel() for p in model.parameters()))
    history = fit(model, train_loader, val_loader, EPOCHS, LEARNING_RATE)
    plot_history(history, "mlp_hog_curves.png")

    # Final evaluation on the test set (done once, with the best model)
    y_true, y_pred = predict(model, test_loader, device)
    report(y_true, y_pred, "mlp_hog")