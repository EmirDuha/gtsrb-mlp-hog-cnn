"""
Evaluation helpers shared by all models.

Computes test accuracy, per-class accuracy, the most common
confusions and draws a confusion matrix.
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix

# ---------------------------------------------------------------
# Class names (GTSRB class IDs 0-42)
# ---------------------------------------------------------------
CLASS_NAMES = [
    "Speed limit (20km/h)", "Speed limit (30km/h)", "Speed limit (50km/h)",
    "Speed limit (60km/h)", "Speed limit (70km/h)", "Speed limit (80km/h)",
    "End of speed limit (80km/h)", "Speed limit (100km/h)", "Speed limit (120km/h)",
    "No passing", "No passing for vehicles over 3.5t",
    "Right-of-way at next intersection", "Priority road", "Yield", "Stop",
    "No vehicles", "Vehicles over 3.5t prohibited", "No entry",
    "General caution", "Dangerous curve to the left",
    "Dangerous curve to the right", "Double curve", "Bumpy road",
    "Slippery road", "Road narrows on the right", "Road work",
    "Traffic signals", "Pedestrians", "Children crossing",
    "Bicycles crossing", "Beware of ice/snow", "Wild animals crossing",
    "End of all speed and passing limits", "Turn right ahead",
    "Turn left ahead", "Ahead only", "Go straight or right",
    "Go straight or left", "Keep right", "Keep left",
    "Roundabout mandatory", "End of no passing",
    "End of no passing by vehicles over 3.5t",
]


# ---------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------
@torch.no_grad()
def predict(model, loader, device):
    """Return true labels and predicted labels for every sample in the loader."""
    model.eval()
    all_labels, all_preds = [], []
    for xb, yb in loader:
        output = model(xb.to(device))
        all_preds.append(output.argmax(dim=1).cpu())
        all_labels.append(yb)
    return torch.cat(all_labels).numpy(), torch.cat(all_preds).numpy()


# ---------------------------------------------------------------
# Report
# ---------------------------------------------------------------
def report(y_true, y_pred, model_name, n=5):
    """Print accuracy, worst classes and top confusions; save a confusion matrix plot."""
    accuracy = (y_true == y_pred).mean()
    cm = confusion_matrix(y_true, y_pred, labels=range(43))
    per_class_acc = cm.diagonal() / cm.sum(axis=1)

    print(f"\n{model_name} - test accuracy: {accuracy:.4f}")

    print(f"\nWorst {n} classes:")
    for c in np.argsort(per_class_acc)[:n]:
        print(f"  {c:2d}  {CLASS_NAMES[c]:<42} {per_class_acc[c]:.3f}")

    errors = cm.copy()
    np.fill_diagonal(errors, 0)
    print(f"\nTop {n} confusions (true -> predicted):")
    for idx in np.argsort(errors, axis=None)[::-1][:n]:
        true_c, pred_c = np.unravel_index(idx, errors.shape)
        print(f"  {CLASS_NAMES[true_c]} -> {CLASS_NAMES[pred_c]}: {errors[true_c, pred_c]} images")

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm / cm.sum(axis=1, keepdims=True), cmap="Blues", square=True,
                cbar_kws={"label": "Fraction of true class"})
    plt.xlabel("Predicted class")
    plt.ylabel("True class")
    plt.title(f"{model_name} - confusion matrix (test set)")
    plt.tight_layout()
    plt.savefig(f"results/{model_name}_confusion_matrix.png", dpi=150)
    plt.show()

    return accuracy, per_class_acc