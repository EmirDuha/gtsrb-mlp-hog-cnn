"""
Baseline model: MLP trained on raw pixels.

Each 32x32x3 image is flattened into a vector of 3072 values
and classified by a fully connected network (3072 -> 512 -> 256 -> 43,
1,715,755 parameters). Adam, lr=1e-3, batch size 128, 30 epochs.

Results (seed 0)
----------------
- Best validation accuracy: 91.5%   Test accuracy: 88.7%
- Overfitting: train accuracy reaches ~98%, validation loss is lowest
  around epoch 14 and then slowly increases. Validation accuracy
  fluctuates strongly between epochs (83-91%).
- Worst classes are triangular warning signs: pedestrians (50%),
  ice/snow (51%), double curve (56%), general caution (59%),
  road narrows on the right (61%).
- Most errors are between visually similar signs:
  * speed limits (80 -> 50: 56 images, 100 -> 120: 52, 50 -> 30: 41)
  * general caution -> traffic signals (55): both are triangles with a
    vertical shape in the middle.
- Conclusion: raw pixels capture shape and colour but not the small
  inner details (digits, pictograms) that separate similar signs.
  All methods in the reference paper perform better (LDA on HOG 1: 93.18%).
- With the smaller stage-1 training set the test accuracy was 86.7% and
  80 -> 50 alone caused 121 errors: raw pixels profit most from more data.

Outputs: mlp_raw_curves.png, mlp_raw_confusion_matrix.png
"""

import torch
from torch import nn

from data_utils import load_data, train_val_split
from evaluation import predict, report
from training import device, fit, make_loader, plot_history, set_seed

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------
SEED = 0
BATCH_SIZE = 128
EPOCHS = 30
LEARNING_RATE = 1e-3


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
    """Fully connected network: input -> 512 -> 256 -> 43."""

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
    model = MLP().to(device)
    print("Number of parameters:", sum(p.numel() for p in model.parameters()))
    history = fit(model, train_loader, val_loader, EPOCHS, LEARNING_RATE)
    plot_history(history, "mlp_raw_curves.png")

    # Final evaluation on the test set (done once, with the best model)
    y_true, y_pred = predict(model, test_loader, device)
    report(y_true, y_pred, "mlp_raw")