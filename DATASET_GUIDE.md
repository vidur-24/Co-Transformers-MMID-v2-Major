# Dataset Preparation Guide: Co-Transformers Reproduction

This document describes how datasets are obtained, structured, and validated for training and evaluating the **Co-Transformers** framework based on **Protocol-CAT** and **IMDL-BenCo**.

---

## 1. Benchmark Evaluation Datasets

The AAAI 2026 paper evaluates manipulation localization across five standard benchmarks:

| Benchmark | Tampering Types | Test Samples | Format in Codebase |
| :--- | :--- | :--- | :--- |
| **Columbia** | Splicing (uncompressed) | 363 (180 spliced, 183 authentic) | JSON manifest (`Columbia.json`) |
| **COVERAGE** | Copy-Move (similar objects) | 200 (100 tampered, 100 authentic) | JSON manifest (`coverage.json`) |
| **CASIAv1** | Splicing, Copy-Move | 1,721 (921 tampered, 800 authentic) | Directory (`CASIA1.0/Tp`, `Gt`) |
| **NIST16** | Realistic Splicing/Removal | 564 tampered | Directory (`NIST16_1024_cleaning/`) |
| **AutoSplice** | Generative Splicing | 3,621 tampered/authentic | JSON manifest (`AutoSplice.json`) |

---

## 2. IMDL-BenCo Standard Dataset Formats

IMDL-BenCo supports two standardized dataset loading protocols:

### A. JsonDataset Format
A single `.json` file containing a list of `[image_path, mask_path]` pairs:
```json
[
  ["/path/to/image_001.png", "/path/to/mask_001.png"],
  ["/path/to/image_002.png", "Negative"]
]
```
- If the image is tampered: provide the absolute path to the binary mask (`0` = pristine, `255` = forged).
- If the image is authentic/negative: provide `"Negative"`. `JsonDataset` automatically creates a zero mask.

### B. ManiDataset Format
A directory containing two matched subdirectories:
```text
dataset_dir/
├── Tp/    # Tampered and authentic images
└── Gt/    # Corresponding ground truth masks
```
Files in `Tp` and `Gt` are matched alphabetically.

---

## 3. Automated Dataset Preparation Script

We provide `prepare_datasets.py` to automatically download, verify, extract, and index the datasets:

```bash
python prepare_datasets.py
```

This script:
1. Downloads the parquet archives from HuggingFace (`ThaneJoss/Columbia` and `ThaneJoss/COVERAGE`).
2. Extracts high-resolution images to `datasets/Columbia/images` and `datasets/COVERAGE/images`.
3. Extracts binary ground-truth masks to `datasets/Columbia/masks` and `datasets/COVERAGE/masks`.
4. Formats clean, portable JSON manifests (`datasets/Columbia.json` and `datasets/coverage.json`).
5. Generates `test_datasets_local.json` ready for `run_evaluation.py`.

---

## 4. Full Training Dataset (Protocol-CAT)

Under the standard **Protocol-CAT** (Ma et al. 2024b), full training is conducted on a balanced multi-source combination:
- **CASIA v2.0**: 5,123 tampered images + 7,491 authentic images
- **Fantastic Reality**: High-resolution tampered scenes
- **IMD2020**: In-the-wild manipulations
- **tampCOCO**: Spliced, copy-moved, and inpainted COCO subsets

The dataset manifest for training is provided in `balanced_dataset.json`. For cloud execution, use the provided `CoTransformers_Cloud_GPU_Training_and_Reproduction.ipynb` notebook.
