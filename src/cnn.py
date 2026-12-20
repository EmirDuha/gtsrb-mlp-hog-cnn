"""
CNN trained from scratch on 32x32 colour images.

Three convolutional stages (32, 64, 128 filters) followed by a small
fully connected classifier (675,019 parameters). Same training
settings as the MLP models (Adam, lr=1e-3, batch 128, 30 epochs),
no data augmentation or regularization.

Results (seed 0)
----------------
- Best validation accuracy: 98.0%   Test accuracy: 96.3%
- Best of the three basic models with the fewest parameters:
  3 points above HOG + MLP.
- Train accuracy is 98% after 3 epochs and ~100% afterwards, but the
  validation loss keeps decreasing slowly, so overfitting is much
  weaker than with the MLPs.
- Colour helps: grey "end of" signs are recognized much better than
  with HOG.
- Triangular warning signs are the main problem: pedestrians (52%),
  double curve (61%), ice/snow (74%), dangerous curve left (77%).
  They differ only in a small pictogram and are among the rarest
  classes. Top confusions: double curve -> general caution (25),
  100 -> 120 (24), traffic signals -> road work (19).
- With the stage-1 training set (21,300 images from 710 physical signs)
  the CNN reached only 93.6 ± 1.0% and was barely better than HOG:
  it memorized the training set within a few epochs. The CNN profits
  most from the full training set (+2.7 points).

Outputs: cnn_curves.png, cnn_confusion_matrix.png
"""

import torch
from torch import nn

from data_utils import load_data, train_val_split
from evaluation import predict, report
from training import device, fit, make_loader, plot_history, set_seed

# ---------------------------------------------------------------
# Settings (same as the MLP models)
# ---------------------------------------------------------------
SEED = 0
BATCH_SIZE = 128
EPOCHS = 30
LEARNING_RATE = 1e-3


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
    train_loader = make_loader(*to_tensors(X_tr, y_tr), BATCH_SIZE, shuffle=True)
    val_loader = make_loader(*to_tensors(X_val, y_val), 512)
    test_loader = make_loader(*to_tensors(X_test, y_test), 512)

    # Model and training
    set_seed(SEED)
    model = CNN().to(device)
    print("Number of parameters:", sum(p.numel() for p in model.parameters()))
    history = fit(model, train_loader, val_loader, EPOCHS, LEARNING_RATE)
    plot_history(history, "cnn_curves.png")

    # Final evaluation on the test set (done once, with the best model)
    y_true, y_pred = predict(model, test_loader, device)
    report(y_true, y_pred, "cnn")