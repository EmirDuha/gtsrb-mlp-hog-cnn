"""
Preprocessing for the GTSRB dataset.

Crops every image to its traffic sign (ROI), resizes it to 32x32
(and 40x40 for HOG) and saves all images and labels into .npz files.
Uses the official full training set (GTSRB_Final_Training_Images.zip,
39,209 images), the same training set as in the reference paper.

Findings
--------
- Images contain a margin of about 5-6 pixels around the sign. Cropping
  to the ROI removes background and parts of neighbouring signs.
- After resizing to 32x32 (bilinear interpolation) signs remain clearly
  recognizable; large images lose some fine detail.
- Some images are very dark; contrast enhancement (CLAHE) is tested
  as a separate experiment.
- Result: X_train (39209, 32, 32, 3), X_test (12630, 32, 32, 3) and
  about 1,300 unique training tracks of 30 frames each.
- The first version used the smaller stage-1 training split provided by
  torchvision (26,640 images, 888 tracks); see run_seeds.py for how the
  results changed with the full training set.

Outputs: data/gtsrb/gtsrb_32x32.npz, data/gtsrb/gtsrb_40x40.npz,
         preprocessing_examples.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------

DATA_DIR = Path("data/gtsrb")
TRAIN_DIR = DATA_DIR / "GTSRB" / "Final_Training" / "Images"
TEST_DIR = DATA_DIR / "GTSRB" / "Final_Test" / "Images"
IMG_SIZES = (32, 40)  # 32x32 for MLP/CNN on pixels, 40x40 for HOG (as in the paper)


# ---------------------------------------------------------------
# Reading annotations (file names, ROI coordinates, labels)
# ---------------------------------------------------------------

def read_train_annotations():
    """Combine the 43 per-class CSV files into one table with full image paths."""
    tables = []
    for class_dir in sorted(TRAIN_DIR.iterdir()):
        if not class_dir.is_dir():
            continue
        csv_path = class_dir / f"GT-{class_dir.name}.csv"
        df = pd.read_csv(csv_path, sep=";")
        df["Path"] = [class_dir / name for name in df["Filename"]]
        tables.append(df)
    return pd.concat(tables, ignore_index=True)


def read_test_annotations():
    """Read the test CSV (with labels) and add full image paths."""
    df = pd.read_csv(DATA_DIR / "GT-final_test.csv", sep=";")
    df["Path"] = [TEST_DIR / name for name in df["Filename"]]
    return df


# ---------------------------------------------------------------
# Image processing
# ---------------------------------------------------------------

def crop_and_resize(path, x1, y1, x2, y2, size=32):
    """Crop an image to its ROI and resize it. Returns original, cropped and resized images."""
    with Image.open(path) as img:
        img = img.convert("RGB")
        cropped = img.crop((x1, y1, x2, y2))
        resized = cropped.resize((size, size), Image.Resampling.BILINEAR)
    return img, cropped, resized


def build_arrays(df, size):
    """Process every image in the table. Returns images (N, size, size, 3) and labels (N,)."""
    images = np.zeros((len(df), size, size, 3), dtype=np.uint8)
    for i, (_, row) in enumerate(tqdm(df.iterrows(), total=len(df))):
        _, _, resized = crop_and_resize(
            row["Path"], row["Roi.X1"], row["Roi.Y1"], row["Roi.X2"], row["Roi.Y2"], size
        )
        images[i] = np.asarray(resized)
    labels = df["ClassId"].to_numpy()
    return images, labels


# ---------------------------------------------------------------
# Visualization (used once to create preprocessing_examples.png)
# ---------------------------------------------------------------

def show_examples(df, n=4, seed=0):
    """Show original, cropped and resized versions of a few random images."""
    examples = df.sample(n, random_state=seed)
    fig, axes = plt.subplots(n, 3, figsize=(7, 2.25 * n))
    for row_axes, (_, row) in zip(axes, examples.iterrows()):
        original, cropped, resized = crop_and_resize(
            row["Path"], row["Roi.X1"], row["Roi.Y1"], row["Roi.X2"], row["Roi.Y2"]
        )
        for ax, img, title in zip(
            row_axes,
            [original, cropped, resized],
            [f"Original {original.size}", f"Cropped {cropped.size}", f"Resized {resized.size}"],
        ):
            ax.imshow(img)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    plt.tight_layout()
    plt.savefig("results/preprocessing_examples.png", dpi=150)
    plt.show()


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------

if __name__ == "__main__":
    train_df = read_train_annotations()
    test_df = read_test_annotations()
    print("Train rows:", len(train_df))
    print("Test rows:", len(test_df))

    # show_examples(train_df)

    # Track IDs: track numbers restart in every class, so combine class and track
    track_numbers = np.array([int(name.split("_")[0]) for name in train_df["Filename"]])
    tracks_train = train_df["ClassId"].to_numpy() * 1000 + track_numbers
    print("Number of tracks:", len(np.unique(tracks_train)))

    for size in IMG_SIZES:
        output_path = DATA_DIR / f"gtsrb_{size}x{size}.npz"
        if output_path.exists():
            print(f"{output_path} already exists, skipping")
            continue

        print(f"\nProcessing images at {size}x{size}")
        X_train, y_train = build_arrays(train_df, size)
        X_test, y_test = build_arrays(test_df, size)
        print("X_train:", X_train.shape, "X_test:", X_test.shape)

        np.savez_compressed(
            output_path,
            X_train=X_train, y_train=y_train, tracks_train=tracks_train,
            X_test=X_test, y_test=y_test,
        )
        print("Saved to", output_path)