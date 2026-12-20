"""
CNN on CLAHE-enhanced images, optionally with data augmentation.

    python src/cnn_clahe.py            -> CLAHE only
    python src/cnn_clahe.py --augment  -> CLAHE + data augmentation

Same network and training settings as cnn.py.

Results
-------
                         validation   test
CNN (plain)                 93.7%     93.8%
CNN + CLAHE                 95.4%     95.1%
CNN + augmentation          96.5%     97.2%
CNN + CLAHE + augmentation  96.7%     97.3%

- CLAHE alone: +1.3 points; validation improves by the same amount.
  Learning is much faster (validation accuracy after 1 epoch: 78% vs 40%).
- CLAHE on top of augmentation: only +0.1 points, well within run-to-run
  variation. Augmentation already varies brightness and contrast, so the
  two methods partly solve the same problem.
- Grey "end of" signs get worse with CLAHE alone (end of speed limit 80:
  65%), probably because higher contrast makes grey look closer to the
  red-bordered versions.
- Remaining errors come in groups of ~25-30 images, i.e. whole tracks
  of a single physical sign are misclassified (e.g. priority road ->
  no vehicles: 28). Worst class: pedestrians (55%), mostly confused
  with general caution.

Outputs: cnn_clahe_curves.png, cnn_clahe_confusion_matrix.png,
         cnn_clahe_augmented_curves.png, cnn_clahe_augmented_confusion_matrix.png
"""

import argparse
from pathlib import Path
import torch

from augmentation import augment_batch
from cnn import CNN, to_tensors
from contrast import apply_clahe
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
    parser = argparse.ArgumentParser(description="Train the CNN on CLAHE-enhanced images.")
    parser.add_argument("--augment", action="store_true", help="also use data augmentation")
    args = parser.parse_args()

    name = "cnn_clahe_augmented" if args.augment else "cnn_clahe"
    print("Device:", device, "| Experiment:", name)

    # Data (CLAHE is applied to every image before splitting)
    X_train, y_train, tracks_train, X_test, y_test = load_data(size=32)
    X_train = apply_clahe(X_train)
    X_test = apply_clahe(X_test)

    X_tr, y_tr, X_val, y_val, _, _ = train_val_split(X_train, y_train, tracks_train)
    train_loader = make_loader(*to_tensors(X_tr, y_tr), BATCH_SIZE, shuffle=True)
    val_loader = make_loader(*to_tensors(X_val, y_val), 512)
    test_loader = make_loader(*to_tensors(X_test, y_test), 512)

    # Model and training
    set_seed(SEED)
    model = CNN().to(device)
    augment = augment_batch if args.augment else None
    history = fit(model, train_loader, val_loader, EPOCHS, LEARNING_RATE, augment=augment)
    plot_history(history, f"{name}_curves.png")

    # Final evaluation on the test set (done once, with the best model)
    y_true, y_pred = predict(model, test_loader, device)
    report(y_true, y_pred, name)

    # Save the trained weights (used later for analysis and the predict app)
    Path("models").mkdir(exist_ok=True)
    torch.save(model.state_dict(), f"models/{name}.pt")
    print("Saved to", f"models/{name}.pt")