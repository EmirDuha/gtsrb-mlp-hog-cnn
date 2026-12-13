"""
Shared training utilities for all models.

Device selection, seeding, data loaders, one-epoch training and
evaluation, the full training loop with best-model selection, and
plotting of learning curves.
"""

import copy

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------
# Setup
# ---------------------------------------------------------------
def set_seed(seed=0):
    """Make weight initialization and data shuffling reproducible."""
    torch.manual_seed(seed)


def make_loader(X, y, batch_size, shuffle=False):
    """Wrap input and label tensors in a DataLoader."""
    return DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=shuffle)


# ---------------------------------------------------------------
# One epoch
# ---------------------------------------------------------------
def train_one_epoch(model, loader, loss_fn, optimizer, augment=None):
    """Train for one pass over the data. Returns mean loss and accuracy."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        if augment is not None:
            xb = augment(xb)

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


# ---------------------------------------------------------------
# Full training loop
# ---------------------------------------------------------------
def fit(model, train_loader, val_loader, epochs, lr, augment=None, verbose=True):
    """
    Train with Adam and cross-entropy loss, keeping the weights with the
    best validation accuracy. The best weights are loaded into the model
    at the end. Returns the training history.
    """
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc, best_state = 0.0, None

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, loss_fn, optimizer, augment)
        val_loss, val_acc = evaluate(model, val_loader, loss_fn)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

        if verbose:
            print(f"Epoch {epoch:2d} | train loss {train_loss:.3f} acc {train_acc:.3f} "
                  f"| val loss {val_loss:.3f} acc {val_acc:.3f}")

    if verbose:
        print(f"Best validation accuracy: {best_val_acc:.4f}")
    model.load_state_dict(best_state)
    return history


# ---------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------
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
    plt.savefig(f"results/{filename}", dpi=150)
    plt.show()