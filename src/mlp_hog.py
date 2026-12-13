"""
MLP trained on HOG features (HOG 1 settings of the reference paper).

Same network and training settings as mlp_raw.py; only the input
changes: 1568 HOG values instead of 3072 raw pixels
(1568 -> 512 -> 256 -> 43, 945,707 parameters).

Results
-------
- Best validation accuracy: 93.5%   Test accuracy: 93.1%
- Same accuracy as the paper's LDA (HOG 1, 93.18%), but our own LDA on
  the same features and data reaches only 90.90% (see lda_hog.py), so
  the MLP is 2.1 points better than the paper's method on our features.
- Train accuracy reaches 100% after 7 epochs; validation accuracy is
  stable at 93.5% from epoch 9 while validation loss slowly increases
  (overfitting). Curves are much smoother than with raw pixels.
- Rare classes improve strongly (20 km/h: 20% -> ~90%).
- Worst classes are now the grey "end of" signs: end of no passing (68%),
  end of speed limit 80 (69%), end of no passing 3.5t (70%). HOG uses
  only edge orientations and ignores colour, so signs that share a shape
  but differ in colour (e.g. "no passing" vs "end of no passing") are
  confused.
- Remaining confusions: speed limits (60 -> 80: 44, 120 -> 80: 25) and
  triangular warning signs.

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