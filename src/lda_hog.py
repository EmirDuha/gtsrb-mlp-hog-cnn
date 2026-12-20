"""
Linear Discriminant Analysis (LDA) on HOG 1 features: the method behind
the paper's "LDA (HOG 1)" result (93.18%).

LDA has no random initialization and no hyperparameters to tune, so a
single run is enough. Two versions are trained:
  1. on the same 31,349 training images as the neural networks
  2. on all 39,209 training images (train + validation), because LDA
     does not need a validation set for model selection. This is the
     same training set as in the paper.

Results
-------
- 31,349 training images: validation 94.38%, test 91.52%
- 39,209 training images: test 92.05%
- Paper (LDA, HOG 1, same 39,209 training images): 93.18%
- With the stage-1 training split (26,640 images) the result was 91.37%,
  so more data gives +0.7 points. Even with identical training data we
  stay 1.1 points below the paper; the remaining gap comes from
  implementation details of the HOG features (the paper used the
  organizers' own HOG implementation, we use scikit-image).
- On the same features and data, the MLP is 1.7 points better
  (93.25% vs 91.52%): the non-linear decision boundaries help.
- Most errors are between speed limits (30 -> 80: 51, 100 -> 120: 45,
  60 -> 80: 43, 30 -> 50: 43). Worst classes: end of all speed and
  passing limits (50%) and beware of ice/snow (51%). HOG ignores colour,
  so grey "end of" signs are confused with similar red-bordered signs.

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