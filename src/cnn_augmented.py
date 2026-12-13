"""
CNN with data augmentation.

Same network and training settings as cnn.py; every training batch is
randomly augmented (see augmentation.py). Validation and test images
are not changed.

Results
-------
- Best validation accuracy: 96.7%   Test accuracy: 96.0%
- +2.1 points over the plain CNN (93.8%); test error drops from 6.2% to
  4.0%. Above the paper's LDA (HOG 2, 95.68%), just below its random
  forest (96.14%).
- Much less overfitting: train accuracy stays below 100%, the lowest
  validation loss is 0.153 (plain CNN: 0.374). Best validation accuracy
  is reached in the last epoch, so longer training may help.
- Large gains on slippery road (68% -> ~100%), end of speed limit 80
  (76% -> ~100%) and ice/snow (49% -> 67%).
- Remaining errors: small pictograms in triangular warning signs
  (right-of-way -> ice/snow: 43, general caution <-> pedestrians: 60)
  and dark images (50 km/h -> no vehicles: 35, digits not visible).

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