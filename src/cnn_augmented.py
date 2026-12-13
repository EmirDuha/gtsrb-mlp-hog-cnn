"""
CNN with data augmentation.

Same network and training settings as cnn.py; every training batch is
randomly augmented (see augmentation.py). Validation and test images
are not changed.

Results
-------
- Best validation accuracy: 96.5%   Test accuracy: 97.2%
- +3.4 points over the plain CNN (93.8%). Above the paper's random
  forest (96.14%), below its CNNs (98.31% and 99.46%).
- Much less overfitting: train accuracy stays below 100% and the
  validation loss does not keep rising.
- With the first (per-image loop) augmentation the result was 96.7%
  validation / 96.0% test. Both versions apply the same transformations,
  so the 1.2-point test difference mainly shows run-to-run variation
  (random initialization and epoch selection). Final results should be
  averaged over several seeds.
- Triangular warning signs improve strongly: pedestrians 50% -> ~100%,
  ice/snow 49% -> 89%, double curve 56% -> 84%.
- Most remaining errors are between speed limits
  (60 -> 80: 31, 50 -> 30: 28, 70 -> 30: 21).
  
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