# Traffic Sign Recognition with Artificial Neural Networks

Comparison of a raw-pixel MLP, a HOG-based MLP and a CNN trained from scratch on the German Traffic Sign Recognition Benchmark (GTSRB), including the effect of contrast enhancement (CLAHE) and data augmentation.

**Reference paper:** Stallkamp, J., Schlipsing, M., Salmen, J., & Igel, C. (2012). Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition. *Neural Networks*, 32, 323–332. https://doi.org/10.1016/j.neunet.2012.02.016

## Results

Test accuracy on the official GTSRB test set (12,630 images). Neural networks were trained with 3 random seeds; values are mean ± standard deviation.

| Model | Validation (%) | Test (%) |
|---|---|---|
| MLP, raw pixels | 88.27 ± 0.39 | 86.71 ± 0.02 |
| LDA, HOG 1 (single run) | 91.91 | 90.90 |
| MLP, HOG 1 | 93.43 ± 0.42 | 93.04 ± 0.09 |
| CNN | 94.08 ± 1.74 | 93.63 ± 1.02 |
| CNN + CLAHE | 95.87 ± 0.25 | 95.54 ± 0.39 |
| CNN + augmentation | 96.90 ± 0.65 | 96.25 ± 0.74 |
| **CNN + CLAHE + augmentation** | **97.41 ± 0.37** | **96.91 ± 0.56** |

![Comparison with the reference paper]((results/results_comparison.png))

### Main findings

- **HOG features vs. raw pixels:** with the same MLP, HOG features improve test accuracy from 86.7% to 93.0%. Our MLP on HOG 1 matches the paper's LDA (HOG 1) result of 93.18%; LDA on our own HOG features reaches 90.9% (91.4% with all 26,640 training images), so the non-linear MLP adds about 2 points over the paper's linear method.
- **A plain CNN is not enough:** without augmentation or contrast enhancement the CNN is not clearly better than HOG + MLP (93.6 ± 1.0% vs. 93.0 ± 0.1%) and is much less stable across seeds. It memorizes the training set within a few epochs, because the 21,300 training images come from only 710 physical signs.
- **Data augmentation** gives the largest gain (+2.6 points) and strongly reduces overfitting.
- **CLAHE** gives +1.9 points without augmentation, speeds up learning and makes results much more stable. On top of augmentation it adds a smaller but consistent +0.7 points.
- **Remaining errors** are mostly between speed limits (e.g. 60 → 80 km/h) and between triangular warning signs with small pictograms (e.g. pedestrians vs. general caution). HOG ignores colour, so HOG-based models confuse grey "end of" signs with their red-bordered counterparts; the CNN does not.
- **Compared to the paper**, the best model is above all classical methods (random forests 96.14%, LDA 95.68%) and 1.4 points below Sermanet & LeCun's multi-scale CNN (98.31%), using a small network (675k parameters) and about half of the paper's training data.

## Method

- **Data:** GTSRB as provided by `torchvision` (26,640 training images, the stage-1 training split of the competition, and the official 12,630 test images).
- **Preprocessing:** every image is cropped to its sign using the ROI annotations and resized to 32×32 (40×40 for HOG) with bilinear interpolation.
- **Validation split:** 20% of the training data, split **by track** (the 30 frames of one physical sign stay together) and stratified by class, to avoid near-duplicate images in both sets. Result: 21,300 train / 5,340 validation images.
- **HOG features:** "HOG 1" settings of the paper — 40×40 colour images, 5×5-pixel cells, 2×2-cell blocks, 8 unsigned orientations → 1,568 features.
- **Models:**
  - MLP: input → 512 → 256 → 43 with ReLU
  - CNN: Conv(32)×2 → Pool → Conv(64)×2 → Pool → Conv(128) → Pool → FC(256) → FC(43), 675,019 parameters
- **Training:** Adam (lr = 0.001), cross-entropy loss, batch size 128, 30 epochs; the weights with the best validation accuracy are kept and evaluated once on the test set.
- **CLAHE:** applied to the lightness channel of the LAB colour space (clip limit 2.0, 4×4 tiles), so colours are preserved.
- **Data augmentation:** random rotation (±15°), shift (±2 px), scaling (0.9–1.1), brightness and contrast (±30%), applied per image on the GPU. No horizontal flips, since they would change the meaning of signs such as "keep left".

## Requirements

- Windows 10/11 (the commands below are for PowerShell)
- [Python 3.12](https://www.python.org/downloads/) — tick **"Add Python to PATH"** during installation
- [Git](https://git-scm.com/)
- [VS Code](https://code.visualstudio.com/) with the **Python** and **Jupyter** extensions (Microsoft)
- Optional: an NVIDIA GPU with an up-to-date driver for faster training

## Setup

### 1. Clone the repository

```
git clone https://github.com/EmirDuha/gtsrb-mlp-hog-cnn.git
cd gtsrb-mlp-hog-cnn
```

### 2. Create and activate a virtual environment

```
python -m venv .venv
.venv\Scripts\activate
```

The prompt should now start with `(.venv)`. If PowerShell says *"running scripts is disabled"*, run this once and try again:

```
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

In VS Code, select the interpreter: `Ctrl+Shift+P` → **Python: Select Interpreter** → `.venv`.

### 3. Install PyTorch

PyTorch is installed separately because the GPU and CPU versions come from different sources.

**With an NVIDIA GPU:**

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu134
```

This build needs a recent NVIDIA driver. Run `nvidia-smi` and check that the *CUDA Version* in the top-right corner is **13.4 or higher**; if not, update the driver from nvidia.com first.

**Without an NVIDIA GPU (CPU only):**

```
pip install torch torchvision
```

The download is about 2–3 GB for the GPU version. On a slow connection, add `--timeout 300 --retries 10` to the command.

### 4. Install the other packages

```
pip install -r requirements.txt
```

### 5. Check the installation

```
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`True` means PyTorch can use the GPU. `False` is fine for CPU-only machines (training will be slower).

## Reproducing the results

Run all commands from the project folder (not from inside `src`).

**1. Download the dataset** (about 350 MB, into `data/`):

```
python -c "from torchvision.datasets import GTSRB; GTSRB('data', split='train', download=True); GTSRB('data', split='test', download=True)"
```

**2. Preprocess** (crop and resize to 32×32 and 40×40, 3–5 minutes):

```
python src/preprocess.py
```

**3. Compute HOG features** (about 20 seconds):

```
python src/hog_features.py
```

**4. Train and evaluate single models** (each opens its learning curves and confusion matrix):

```
python src/mlp_raw.py
python src/lda_hog.py
python src/mlp_hog.py
python src/cnn.py
python src/cnn_augmented.py
python src/cnn_clahe.py
python src/cnn_clahe.py --augment
```

**5. Run every experiment with 3 seeds** (20–30 minutes on an RTX 4060) and draw the summary figure:

```
python src/run_seeds.py
python src/plot_results.py
```

CNN results can differ slightly between runs even with the same seed, because some GPU convolution algorithms are not deterministic.

## Project files

| File | Purpose |
|---|---|
| `src/explore_data.py` | Dataset exploration: sample images, class distribution, image sizes |
| `src/preprocess.py` | Crops every image to its sign (ROI), resizes to 32×32 and 40×40, saves `.npz` files |
| `src/data_utils.py` | Loads the preprocessed data and makes the track-based train/validation split |
| `src/hog_features.py` | Computes HOG 1 features |
| `src/contrast.py` | CLAHE contrast enhancement |
| `src/augmentation.py` | Random data augmentation on the GPU |
| `src/training.py` | Shared training loop, evaluation per epoch, learning-curve plots |
| `src/evaluation.py` | Test accuracy, per-class accuracy, top confusions, confusion matrix |
| `src/mlp_raw.py` | MLP on raw pixels |
| `src/lda_hog.py` | LDA on HOG features (the paper's method) |
| `src/mlp_hog.py` | MLP on HOG features |
| `src/cnn.py` | CNN trained from scratch |
| `src/cnn_augmented.py` | CNN with data augmentation |
| `src/cnn_clahe.py` | CNN on CLAHE-enhanced images, optionally with augmentation |
| `src/run_seeds.py` | Runs every experiment with several seeds → `results/results_seeds.csv`, `results/results_summary.csv` |
| `src/plot_results.py` | Summary figure comparing all models with the paper → `(results/results_comparison.png)` |

Every file starts with a docstring describing what it does and the results it produced.