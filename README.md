# cv-data-audit

[![CI](https://github.com/VartikaRaj2512/cv-data-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/VartikaRaj2512/cv-data-audit/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/cv-data-audit.svg)](https://pypi.org/project/cv-data-audit/)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green.svg)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Zero-config pre-flight scanner for Computer Vision dataset leakage and "Clever Hans" shortcut learning.**

Models frequently hit 99% validation accuracy during training only to fail in production because of subtle dataset flaws—such as burst-mode photos split across `train`/`val`, hospital watermarks hidden in image borders, or class-specific camera EXIF signatures. `cv-data-audit` catches these silent bugs on your CPU in seconds **before** you burn GPU hours training.

![Pre-Flight Audit Results](demo.png)

---

## Features & What It Catches

| Audit Check | How It Works | Real-World Failure Prevented |
| :--- | :--- | :--- |
| **1. Cross-Split Near-Duplicates** | Computes 64-bit difference hashes (**dHash**) and runs vectorized NumPy XOR + popcount matching across splits (`train` vs. `val`/`test`) within a configurable Hamming distance, scaling to 100k+ images in seconds. | Burst-mode frames, slightly cropped photos, or re-compressed JPEGs leaking between training and validation sets. |
| **2. Outer 5% Border Shortcut Probe** | Masks out the center 90% of every image, extracts 16-bin RGB histograms from only the outer 5% border pixels, and runs cross-validated Logistic Regression. | **"Clever Hans" learning**—where models cheat by memorizing background frames, scanner borders, or corner watermarks instead of the object. |
| **3. EXIF & Dimension Fingerprints** | Audits image `(Width, Height)` tuples and EXIF camera model tags (`0x0110`) per class to detect disjoint distributions. | Models memorizing image resolution or camera sensor noise because positive and negative classes were collected from different sources. |

---

## Quickstart

### Installation
```bash
pip install cv-data-audit
```

Or install from source:
```bash
git clone https://github.com/VartikaRaj2512/cv-data-audit.git
cd cv-data-audit
pip install -e .
```

### Run an Audit
Point `cv-data-audit` at any standard ImageFolder dataset directory:
```bash
cv-data-audit ./my_dataset
```

### CLI Options
```bash
# Adjust near-duplicate sensitivity (default: 4; lower = stricter, higher = catches heavier crops/edits)
cv-data-audit ./my_dataset --hash-threshold 6

# Automatically quarantine leaked validation/test duplicates into _quarantine/
cv-data-audit ./my_dataset --dedupe

# Export a self-contained dark-mode HTML visual report with side-by-side thumbnails and border mask preview
cv-data-audit ./my_dataset --report audit.html
```

---

## Python API (PyTorch & Hugging Face)

Audit in-memory PyTorch `Dataset` / `torchvision.datasets.ImageFolder` objects or Hugging Face `datasets.Dataset` splits directly in Python (supporting `(image, label)` tuples or `{"image": ..., "label": ...}` dicts with PIL Images, NumPy arrays, or CHW/HWC tensors):

```python
from cv_data_audit import audit_datasets

report = audit_datasets(train_ds, val_ds, hash_threshold=4, border_pct=0.05, report_path="audit.html")
print(report["cross_split_duplicates"]["count"])
print(report["border_shortcut"])
print(report["metadata_leaks"])
```

---

## Expected Dataset Structure

Works out-of-the-box with standard `split/class/image` directory layouts (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.tiff`):

```text
my_dataset/
├── train/
│   ├── class_a/
│   │   ├── img_001.jpg
│   │   └── img_002.jpg
│   └── class_b/
│       └── img_003.jpg
└── val/
    ├── class_a/
    └── class_b/
```

---

## Roadmap

- [x] `--dedupe` flag to automatically quarantine leaked validation duplicates
- [x] PyTorch `Dataset` & Hugging Face `datasets` in-memory audit wrappers
- [x] Exportable HTML visual diff report highlighting border shortcut heatmaps
- [x] Sub-second vectorized NumPy duplicate detection on 100k+ image datasets

## Contributing

Contributions, bug reports, and feature requests are welcome! Feel free to open an issue or submit a pull request.
