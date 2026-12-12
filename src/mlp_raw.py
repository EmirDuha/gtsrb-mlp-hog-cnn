"""
Baseline model: MLP trained on raw pixels.

Each 32x32x3 image is flattened into a vector of 3072 values
and classified by a fully connected network (3072 -> 512 -> 256 -> 43,
1,715,755 parameters). Adam, lr=1e-3, batch size 128, 30 epochs.

Results
-------
- Best validation accuracy: 88.5%   Test accuracy: 86.7%
- Clear overfitting: train accuracy reaches ~98%, validation loss stops
  improving after ~7 epochs. Validation accuracy fluctuates strongly
  between epochs.
- Worst classes are the rarest ones: 20 km/h (20%), road narrows on the
  right (39%), pedestrians (47%), double curve (53%), ice/snow (56%).
- Most errors are between visually similar signs:
  * speed limits (80 -> 50: 121 images, 30 -> 50: 71, 100 -> 80: 37)
  * triangular warning signs (road work -> wild animals, pedestrians ->
    bicycles crossing).
- Blue circular signs (33-40) are recognized almost perfectly.
- Conclusion: raw pixels capture shape and colour but not the small
  inner details (digits, pictograms) that separate similar signs.
  All methods in the reference paper perform better (LDA on HOG 1: 93.18%).

Outputs: mlp_raw_curves.png, mlp_raw_confusion_matrix.png
"""

import copy

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data_utils import load_data, train_val_split
from evaluation import predict, report

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
SEED = 0
BATCH_SIZE = 128
EPOCHS = 30
LEARNING_RATE = 1e-3

torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------
def to_tensors(X, y):
    """Flatten images, scale pixels to [0, 1] and convert to PyTorch tensors."""
    X = torch.tensor(X, dtype=torch.float32).reshape(len(X), -1) / 255.0
    y = torch.tensor(y, dtype=torch.long)
    return X, y


# ---------------------------------------------------------------
# Model
# ---------------------------------------------------------------
class MLP(nn.Module):
    """Fully connected network: 3072 -> 512 -> 256 -> 43."""

    def __init__(self, input_size=32 * 32 * 3, num_classes=43):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.layers(x)


# ---------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------
def train_one_epoch(model, loader, loss_fn, optimizer):
    """Train for one pass over the data. Returns mean loss and accuracy."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()
        output = model(xb)
        loss = loss_fn(output, yb)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(xb)
        correct += (output.argmax(dim=1) == yb).sum().item()
        total += len(xb)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, loss_fn):
    """Measure loss and accuracy without updating the model."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        output = model(xb)
        total_loss += loss_fn(output, yb).item() * len(xb)
        correct += (output.argmax(dim=1) == yb).sum().item()
        total += len(xb)
    return total_loss / total, correct / total


def plot_history(history, filename):
    """Plot training and validation loss/accuracy per epoch."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, history["train_loss"], label="Train")
    ax1.plot(epochs, history["val_loss"], label="Validation")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss")
    ax1.legend()

    ax2.plot(epochs, history["train_acc"], label="Train")
    ax2.plot(epochs, history["val_acc"], label="Validation")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
if __name__ == "__main__":
    print("Device:", device)

    # Data
    X_train, y_train, tracks_train, X_test, y_test = load_data()
    X_tr, y_tr, X_val, y_val, _, _ = train_val_split(X_train, y_train, tracks_train)
    X_tr, y_tr = to_tensors(X_tr, y_tr)
    X_val, y_val = to_tensors(X_val, y_val)

    train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=512)

    # Model, loss function and optimizer
    model = MLP().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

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
    plot_history(history, "mlp_raw_curves.png")

    # Final evaluation on the test set (done once, with the best model)
    model.load_state_dict(best_state)
    X_te, y_te = to_tensors(X_test, y_test)
    test_loader = DataLoader(TensorDataset(X_te, y_te), batch_size=512)
    y_true, y_pred = predict(model, test_loader, device)
    report(y_true, y_pred, "mlp_raw")