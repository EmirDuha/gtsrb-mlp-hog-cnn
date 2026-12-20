"""
CNN with data augmentation.

Same network and training settings as cnn.py; every training batch is
randomly augmented (see augmentation.py). Validation and test images
are not changed.

Results (seed 0)
----------------
- Best validation accuracy: 99.05%   Test accuracy: 97.4%
  (97.76 ± 0.50% over 3 seeds, see run_seeds.py)
- +1.5 points over the plain CNN (3-seed means). Above the paper's
  random forest (96.14%), below its CNNs (98.31% and 99.46%).
- Much less overfitting: train accuracy stays below 100% and the
  validation loss keeps decreasing until the end (0.04 at epoch 25).
- Speed limits and "end of" signs improve; the remaining errors are
  mostly triangular warning signs: pedestrians (50%), bumpy road (82%),
  ice/snow (84%), general caution (88%).
- Top confusions: general caution -> road narrows on the right (21),
  80 -> 50 (21), bumpy road -> bicycles crossing (14).
- The first augmentation version (per-image loop) gave 96.0% test,
  the final vectorized version 97.2% with the same transformations:
  single runs vary by about 1 point, so results are averaged over seeds.

Outputs: cnn_augmented_curves.png, cnn_augmented_confusion_matrix.png
"""

from augmentation import augment_batch
from cnn import CNN, to_tensors
from data_utils import load_data, train_val_split
from evaluation import predict, report
from training import device, fit, make_loader, plot_history, set_seed

# ---------------------------------------------------------------
# Settings (same as cnn.py)
# ---------------------------------------------------------------
SEED = 0
BATCH_SIZE = 128
EPOCHS = 30
LEARNING_RATE = 1e-3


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

    # Model and training (with augmentation)
    set_seed(SEED)
    model = CNN().to(device)
    print("Number of parameters:", sum(p.numel() for p in model.parameters()))
    history = fit(model, train_loader, val_loader, EPOCHS, LEARNING_RATE, augment=augment_batch)
    plot_history(history, "cnn_augmented_curves.png")

    # Final evaluation on the test set (done once, with the best model)
    y_true, y_pred = predict(model, test_loader, device)
    report(y_true, y_pred, "cnn_augmented")