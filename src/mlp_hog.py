"""
MLP trained on HOG features (HOG 1 settings of the reference paper).

Same network and training settings as mlp_raw.py; only the input
changes: 1568 HOG values instead of 3072 raw pixels
(1568 -> 512 -> 256 -> 43, 945,707 parameters).

Results
-------
- Best validation accuracy: 93.5%   Test accuracy: 93.1%
- Reproduces the paper's LDA (HOG 1) result of 93.18% almost exactly,
  using only 21,300 training images (the paper used 39,209).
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

import copy

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data_utils import load_hog_features, train_val_split
from evaluation import predict, report
from mlp_raw import MLP, device, evaluate, plot_history, train_one_epoch

# ---------------------------------------------------------------
# Settings (same as mlp_raw.py)
# ---------------------------------------------------------------
SEED = 0
BATCH_SIZE = 128
EPOCHS = 30
LEARNING_RATE = 1e-3

torch.manual_seed(SEED)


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

    F_tr, y_tr = to_tensors(F_tr, y_tr)
    F_val, y_val = to_tensors(F_val, y_val)
    F_te, y_te = to_tensors(F_test, y_test)

    train_loader = DataLoader(TensorDataset(F_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(F_val, y_val), batch_size=512)
    test_loader = DataLoader(TensorDataset(F_te, y_te), batch_size=512)

    # Model, loss function and optimizer
    model = MLP(input_size=F_tr.shape[1]).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    print("Number of parameters:", sum(p.numel() for p in model.parameters()))

    # Training loop
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    best_state = None

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, loss_fn, optimizer)
        val_loss, val_acc = evaluate(model, val_loader, loss_fn)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

        print(f"Epoch {epoch:2d} | train loss {train_loss:.3f} acc {train_acc:.3f} "
              f"| val loss {val_loss:.3f} acc {val_acc:.3f}")

    print(f"Best validation accuracy: {best_val_acc:.4f}")
    plot_history(history, "mlp_hog_curves.png")

    # Final evaluation on the test set (done once, with the best model)
    model.load_state_dict(best_state)
    y_true, y_pred = predict(model, test_loader, device)
    report(y_true, y_pred, "mlp_hog")