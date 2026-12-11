# Traffic Sign Recognition with Artificial Neural Networks

Comparison of a HOG-based MLP, a raw-pixel MLP and a CNN trained from scratch on the German Traffic Sign Recognition Benchmark (GTSRB).

**Reference paper:** Stallkamp, J., Schlipsing, M., Salmen, J., & Igel, C. (2012). Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition. *Neural Networks*, 32, 323–332. https://doi.org/10.1016/j.neunet.2012.02.016

## Requirements

- Windows 10/11 (the commands below are for PowerShell)
- [Python 3.12](https://www.python.org/downloads/) — tick **"Add Python to PATH"** during installation
- [Git](https://git-scm.com/)
- [VS Code](https://code.visualstudio.com/) with the **Python** and **Jupyter** extensions (Microsoft)
- Optional: an NVIDIA GPU with an up-to-date driver for faster training

## Setup

### 1. Clone the repository

```
git clone https://github.com/EmirDuha/Traffic-SignRec.git
cd Traffic-SignRec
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

## Getting the data

The dataset is not stored in the repository. Download it (about 350 MB) into the `data/` folder:

```
python -c "from torchvision.datasets import GTSRB; GTSRB('data', split='train', download=True); GTSRB('data', split='test', download=True)"
```

Then create the preprocessed file (`data/gtsrb/gtsrb_32x32.npz`, takes 1–2 minutes):

```
python preprocess.py
```
