"""
CNN trained from scratch on 32x32 colour images.

Three convolutional stages (32, 64, 128 filters) followed by a small
fully connected classifier. Same training settings as the MLP models.
"""

import copy

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data_utils import load_data, train_val_split
from evaluation import predict, report
from mlp_raw import device, evaluate, plot_history, train_one_epoch

# ---------------------------------------------------------------
# Settings (same as the MLP models)
# ---------------------------------------------------------------
SEED = 0
BATCH_SIZE = 128
EPOCHS = 30
LEARNING_RATE = 1e-3

torch.manual_seed(SEED)


# ---------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------
def to_tensors(X, y):
    """Convert images to (N, 3, 32, 32) float tensors in [0, 1] and labels to long tensors."""
    X = torch.tensor(X, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    y = torch.tensor(y, dtype=torch.long)
    return X, y


# ---------------------------------------------------------------
# Model
# ---------------------------------------------------------------
class CNN(nn.Module):
    """Conv(32)x2 -> Pool -> Conv(64)x2 -> Pool -> Conv(128) -> Pool -> FC(256) -> FC(43)."""

    def __init__(self, num_classes=43):
        super().__init__()
        self.features = nn.Sequential(
            # Stage 1: 3 x 32 x 32 -> 32 x 16 x 16
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Stage 2: 32 x 16 x 16 -> 64 x 8 x 8
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Stage 3: 64 x 8 x 8 -> 128 x 4 x 4
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
if __name__ == "__main__":
    print("Device:", device)

    # Data
    X_train, y_train, tracks_train, X_test, y_test = load_data(size=32)
    X_tr, y_tr, X_val, y_val, _, _ = train_val_split(X_train, y_train, tracks_train)

    X_tr, y_tr = to_tensors(X_tr, y_tr)
    X_val, y_val = to_tensors(X_val, y_val)
    X_te, y_te = to_tensors(X_test, y_test)

    train_loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=512)
    test_loader = DataLoader(TensorDataset(X_te, y_te), batch_size=512)

    # Model, loss function and optimizer
    model = CNN().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    print(model)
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
    plot_history(history, "cnn_curves.png")

    # Final evaluation on the test set (done once, with the best model)
    model.load_state_dict(best_state)
    y_true, y_pred = predict(model, test_loader, device)
    report(y_true, y_pred, "cnn")