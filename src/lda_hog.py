"""
Linear Discriminant Analysis (LDA) on HOG 1 features: the method behind
the paper's "LDA (HOG 1)" result (93.18%).

LDA has no random initialization and no hyperparameters to tune, so a
single run is enough. Two versions are trained:
  1. on the same 21,300 training images as the neural networks
  2. on all 26,640 training images (train + validation), because LDA
     does not need a validation set for model selection

Results
-------
- 21,300 training images: validation 91.91%, test 90.90%
- 26,640 training images: test 91.37%
- Paper (LDA, HOG 1, 39,209 training images): 93.18%
- The gap is most likely due to less training data (LDA estimates a
  1568 x 1568 covariance matrix; 5,340 more images already give
  +0.5 points) and to implementation details of the HOG features.
- On the same features and data, the MLP is 2.1 points better
  (93.04% vs 90.90%): the non-linear decision boundaries help.
- Most errors are between speed limits (30 -> 80: 52, 60 -> 80: 50,
  120 -> 80: 47). Worst class: end of all speed and passing limits (50%),
  confused with 60 and 70 km/h because HOG ignores colour.

Outputs: lda_hog_confusion_matrix.png
"""

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from data_utils import load_hog_features, train_val_split
from evaluation import report

# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
if __name__ == "__main__":
    F_train, y_train, tracks_train, F_test, y_test = load_hog_features()
    F_tr, y_tr, F_val, y_val, _, _ = train_val_split(F_train, y_train, tracks_train)

    # 1. Same training data as the neural networks
    lda = LinearDiscriminantAnalysis()
    lda.fit(F_tr, y_tr)
    print(f"LDA ({len(y_tr):,} training images) | val {lda.score(F_val, y_val):.4f} "
          f"| test {lda.score(F_test, y_test):.4f}")

    # 2. All training images
    lda_full = LinearDiscriminantAnalysis()
    lda_full.fit(F_train, y_train)
    print(f"LDA ({len(y_train):,} training images) | test {lda_full.score(F_test, y_test):.4f}")

    # Detailed report for version 1 (comparable to the neural networks)
    report(y_test, lda.predict(F_test), "lda_hog")