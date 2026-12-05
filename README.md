# Image Forgery Detection & Multi-Manipulation Localization (`Co-Transformers` + `MMID-v2`)

This repository contains our complete Major Project implementation combining:
1. **Model Reproduction & Localization (`Co-Transformers`, AAAI 2026):** Autonomous local verification, upstream bug fixes, benchmark evaluation, qualitative visualization, and Cloud GPU training pipeline for the dual-stream **Co-Transformers** image manipulation localization model.
2. **Automated Multi-Manipulation Dataset (`MMID-v2`):** A 100% automated CPU + Google Colab GPU hybrid pipeline (`MMID_v2_Dataset/`) that synthesizes multi-domain, multi-step, overlapping and disjoint image manipulations with lossless per-step masks, copy-move `source`/`target` pairs, CIELAB $\Delta E^*_{ab}$-verified local color edits, scale-aware ground-truth boundary edges, 4-panel zoomed QA sheets, and Union-Find leakage-free `IMDL-BenCo` splits.

<p align="center">
  <img src="images/model.svg" alt="Co-Transformers Dual-Stream Architecture" width="96%">
</p>

---

## Table of Contents
- [1. Project Overview & Motivation](#1-project-overview--motivation)
- [2. Work Completed So Far](#2-work-completed-so-far)
  - [Part A: Co-Transformers Verification, Fixes & Evaluation](#part-a-co-transformers-verification-fixes--evaluation)
  - [Part B: Automated MMID-v2 Dataset Pipeline (Phase 1 & Phase 2)](#part-b-automated-mmid-v2-dataset-pipeline-phase-1--phase-2)
- [3. Repository Structure](#3-repository-structure)
- [4. Quick Start & Usage](#4-quick-start--usage)
- [5. Future Work & Roadmap](#5-future-work--roadmap)
- [6. Paper Reference & Acknowledgements](#6-paper-reference--acknowledgements)

---

## 1. Project Overview & Motivation

Modern image forensics faces two coupled challenges:
1. **Localization Architecture:** Detecting subtle tampering requires modeling both macroscopic semantic inconsistencies and microscopic sensor/noise traces. **Co-Transformers** pairs a **Hierarchical Edge-Supervised Transformer** (SegFormer `mit_b3` + Edge-Supervised Module) with a **Noise Fusion Module** (Noiseprint++, BayarConv, SRM filters) and **Cross-trace Extraction Transformer** (8 blocks of Multi-Level Forensic Attention + BCIM).
2. **Dataset Structural Gaps:** Existing multi-manipulation benchmarks (e.g., `MMID`, `Syn`, `SMID`) suffer from single-parent COCO domain bias, zero authentic (`0`-edit) controls, flat mutually-exclusive masks that cannot represent overlapping sequential edits, merged copy-move source/target labels, missing local color/tone edit masks, and manual mask-drawing bottlenecks for tiny (`micro`) objects. **MMID-v2** resolves these issues through a fully scripted synthesis, verification, and splitting pipeline inside [`MMID_v2_Dataset/`](MMID_v2_Dataset/MMID_V2_PLAN.md).

---

## 2. Work Completed So Far

### Part A: Co-Transformers Verification, Fixes & Evaluation

- **Architecture & Complexity Verification ([`verify_model.py`](verify_model.py), [`test_complexity.py`](test_complexity.py)):**
  - Verified checkpoint `cotransformers-104.pth` loads with **0 missing keys and 0 unexpected keys**.
  - Measured **171.75 M** parameters (paper Table 3 reports 174 M) and **223.92 GFLOPs** at $512 \times 512$ resolution (paper Table 3 reports 224 GFLOPs).
- **End-to-End Training Sanity Check ([`train_sanity_check.py`](train_sanity_check.py)):**
  - Verified backpropagation through HES-Transformer, Noise Fusion, CE-Transformer, MLF-Attention, BCIM, and Prediction Module across 5 optimization steps (total loss decreased from `0.8725` to `0.8396`; pixel Dice loss decreased from `0.6076` to `0.4016`).
- **Benchmark Evaluation & Qualitative Maps ([`run_evaluation.py`](run_evaluation.py), [`evaluation_results.json`](evaluation_results.json), `visualizations/`):**
  Evaluated on 30 tampered samples per benchmark at threshold `0.5` using `cotransformers-104.pth` (see [`REPRODUCTION_REPORT.md`](REPRODUCTION_REPORT.md) for full analysis):

  | Benchmark | Standard Pixel F1 (Ours) | Permute F1 (Ours) | Paper Table 1 (F1 / Permute) |
  | :--- | :---: | :---: | :---: |
  | **Columbia** (Splicing) | **0.8596** | **0.9686** | 0.9412 / 0.9863 |
  | **COVERAGE** (Copy-Move) | **0.7957** | **0.8282** | 0.6344 / 0.6770 |

- **Upstream Code Fixes Applied:**
  - [`test_complexity.py`](test_complexity.py): Filtered out `VAR_KEYWORD` (`**kwargs`) and `VAR_POSITIONAL` parameters during `inspect.signature` dummy-input construction.
  - [`test.py`](test.py) & [`test_save_images.py`](test_save_images.py): Removed unconditional `model.module` DDP assumption (`model_without_ddp`) and stripped `module.` prefixes for single-GPU/CPU runs.
  - [`prepare_datasets.py`](prepare_datasets.py): Added `os.makedirs(os.path.dirname(...), exist_ok=True)` for nested HuggingFace parquet sample IDs.
- **Cloud Training & Project Documentation:**
  - Created [`CoTransformers_Cloud_GPU_Training_and_Reproduction.ipynb`](CoTransformers_Cloud_GPU_Training_and_Reproduction.ipynb) (generated via [`generate_notebook.py`](generate_notebook.py)) for full 200-epoch Protocol-CAT training and 5-benchmark evaluation.
  - Documented status, datasets, showcase demos ([`showcase_demo.py`](showcase_demo.py)), and final major project report ([`PROJECT_STATUS.md`](PROJECT_STATUS.md), [`DATASET_GUIDE.md`](DATASET_GUIDE.md), [`REPRODUCTION_REPORT.md`](REPRODUCTION_REPORT.md), [`Image_Forgery_Detection_and_Localization_Using_Co_Transformers_Major_Project_Report.docx`](Image_Forgery_Detection_and_Localization_Using_Co_Transformers_Major_Project_Report.docx)).

---

### Part B: Automated MMID-v2 Dataset Pipeline (Phase 1 & Phase 2)

Built a strictly isolated, zero-manual-editing dataset generator inside [`MMID_v2_Dataset/`](MMID_v2_Dataset/MMID_V2_PLAN.md) spanning **Phase 1 (Local Intel i5 CPU / 8GB RAM pipeline)** and **Phase 2 (Google Colab T4 GPU SAM + LaMa / Diffusion Inpainting integration)**:

1. **Multi-Domain Authentic Sourcing ([`01_fetch_sources.py`](MMID_v2_Dataset/builder/01_fetch_sources.py)):**
   - Indexed **343** authentic sources across `coco_2017` (`60` RGB `val2017` images with polygons), `columbia_au` (`183` authentic), and `coverage_au` (`100` authentic), with automatic cross-OS fallback from HuggingFace parquets.
2. **Object Extraction ([`02_extract_objects.py`](MMID_v2_Dataset/builder/02_extract_objects.py) + [`colab_sam_and_inpaint.ipynb`](MMID_v2_Dataset/builder/colab_sam_and_inpaint.ipynb)):**
   - Rasterized COCO polygons (`462` objects) + local CPU SLIC+CIELAB region proposals + Colab T4 GPU **SAM (`facebook/sam-vit-base`)** extraction yielding **979 SAM masks** across `columbia_au` and `coverage_au` (**1,449** total objects stratified across `micro`: `507`, `small`: `433`, `medium`: `330`, `large`: `179`).
3. **Sequential Multi-Step Synthesis + AI Removal ([`03_synthesize_edits.py`](MMID_v2_Dataset/builder/03_synthesize_edits.py)):**
   - Supports `0`, `1`, `2`, and `3–4` edits per image with controlled overlap vs. strict disjoint (`IoU == 0`) placement and a native $\ge 12 \times 12$ px / $\ge 0.05\%$ area floor.
   - **Splicing** (`poisson_blend`, `alpha_feather`, `hard_paste`), **Copy-Move** (separate `_copy_move_src.png` & `_copy_move_tgt.png` masks linked by `pair_id`), **Removal** (`cv2_telea`, `cv2_ns`, TorchScript **LaMa** `big-lama.pt`, and **Stable Diffusion Inpainting** `stable-diffusion-v1-5/stable-diffusion-inpainting` fp16 safetensors), and **Local Color Edits** (`hue`, `saturation`, `brightness_gamma`, `lab_tint` with CIELAB $\Delta E^*_{ab} > 4.0$ extraction and `mean_delta_E >= 10.0` verification).
4. **Unified Export, Ground-Truth Masks & Edges, QA & Splits ([`04_postproc_and_qa.py`](MMID_v2_Dataset/builder/04_postproc_and_qa.py), [`05_compile_splits.py`](MMID_v2_Dataset/builder/05_compile_splits.py)):**
   - Exports `0`-edit authentic controls and tampered outputs through the identical `clean/` PNG + optional benign global post-processing pipeline (`none_lossless`, `jpeg_q94`, `jpeg_q91`, `gamma_subtle`) plus wild `degraded/` JPEG mirrors.
   - Outputs lossless ground truths (`80 / 80` automated QA passed, `0` failures in [`qa_report.json`](MMID_v2_Dataset/data/annotations/qa_report.json)):
     - `data/masks/binary/`: Composite `0/255` masks (`0` all-black for authentic controls).
     - `data/masks/multiclass_latest/`: Color-coded 8-bit indexed PNGs (`mode="P"`, PASCAL VOC style) preserving exact class IDs (`0`: pristine black, `1`: splicing red `[255, 65, 65]`, `2`: copy-move green `[60, 225, 95]`, `3`: removal blue `[60, 160, 255]`, `4`: color-edit amber `[255, 210, 40]`).
     - `data/masks/steps/`: Per-step lossless masks including paired `_copy_move_src.png` & `_copy_move_tgt.png`.
     - `data/masks/edges/composite/` & `data/masks/edges/steps/`: Scale-aware morphological boundary edges (`dilate(M) - erode(M)`) preserving internal overlap boundaries.
     - `data/qa_sheets/`: `80` 4-panel zoomed QA grids (`Full | Zoomed Before/After | 10x Diff | Step Masks + Edges`).
     - `data/annotations/dataset_manifest.json` & Union-Find zero-leakage `data/imdl_manifests/*.json` (`PASS_ZERO_LEAKAGE`: `train` = `50`, `val` = `10`, `test_in_domain` = `10`, `test_ood` = `10`, plus degraded test manifests).

#### Verified Phase 2 Pilot Distribution (80 Images)
- **Domains:** `coco_2017` (`28`), `columbia_au` (`26`), `coverage_au` (`26`)
- **Cardinalities:** `0` edits (`20`), `1` edit (`20`), `2` edits (`25`), `3` edits (`10`), `4` edits (`5`); **`16 / 40`** multi-edit samples (`40%`) have overlapping steps
- **Step Types & Mechanisms (`120` total edit steps):** `splicing` (`39`: `18` Poisson, `19` Alpha, `2` Hard), `removal` (`30`: `17` LaMa, `3` SD-Inpaint, `9` Telea, `1` NS), `color_edit` (`30`: `11` Gamma, `10` Hue, `8` Saturation, `1` LAB-Tint), `copy_move` (`21`: `8` Shift, `7` Shift+Rot, `4` Flip+Rot, `2` Shift+Scale)
- **Scale Tiers:** `micro` (`41`), `small` (`30`), `medium` (`40`), `large` (`9`)

---

## 3. Repository Structure

```text
Co-Transformers-MMID-v2-Major/
├── cotransformer.py                              # CoTransformers dual-stream model
├── models/ & common/                             # HES, CE, Noise Fusion, MLF-Attn, Prediction Head
├── train.py, test.py, test_complexity.py, ...    # IMDL-BenCo training/eval scripts (with local fixes)
├── verify_model.py, run_evaluation.py, ...       # Local CPU verification & evaluation suite
├── prepare_datasets.py                           # Fetch Columbia & COVERAGE benchmarks (excluded >100MB dirs)
├── CoTransformers_Cloud_GPU_Training_and_Reproduction.ipynb
├── PROJECT_STATUS.md, REPRODUCTION_REPORT.md, DATASET_GUIDE.md
├── visualizations/, ref_images/, showcase_*.png
└── MMID_v2_Dataset/
    ├── MMID_V2_PLAN.md                           # Full MMID-v2 specification
    ├── builder/
    │   ├── config.yaml                           # Pilot/production quotas, tiers, edges, OOD rules
    │   ├── common.py                             # Mask/edge/Delta-E/boundary helpers
    │   ├── 01_fetch_sources.py                   # Multi-domain indexing + HF parquet fallback
    │   ├── 02_extract_objects.py                 # COCO polygons, SAM cache import, CPU SLIC+LAB
    │   ├── 03_synthesize_edits.py                # Sequential synthesis + cached/live LaMa & SD
    │   ├── 04_postproc_and_qa.py                 # Unified export, GT masks/edges, QA & 4-panel sheets
    │   ├── 05_compile_splits.py                  # Union-Find zero-leakage splits & IMDL manifests
    │   ├── run_pipeline.py                       # Stages 01–05 orchestrator
    │   ├── package_for_colab.py                  # Lightweight Colab upload bundler
    │   ├── sync_from_colab.py                    # Safe local importer for Colab outputs
    │   └── colab_sam_and_inpaint.ipynb           # Turnkey Phase 2/3 Colab T4 GPU notebook
    └── data/                                     # Verified 80-image Phase 2 pilot dataset
        ├── images/ (clean/, degraded/)
        ├── masks/  (binary/, multiclass_latest/, steps/, edges/composite/, edges/steps/)
        ├── qa_sheets/
        ├── annotations/ (dataset_manifest.json, qa_report.json)
        └── imdl_manifests/ (train.json, val.json, test_in_domain*.json, test_ood*.json)
```

> **Note on excluded large files (`.gitignore`):** Model checkpoints (`ckpt/*.pth`, `pretrained/*.pth`), extracted upstream datasets (`datasets/`), and intermediate raw/model caches (`MMID_v2_Dataset/cache/`) exceed GitHub's 100 MB file limit and are excluded from git. Use `prepare_datasets.py`, `gdown` (see [`README_REPRODUCTION.md`](README_REPRODUCTION.md)), and `01_fetch_sources.py` to populate them when needed.

---

## 4. Quick Start & Usage

### A. Install Dependencies
```bash
pip install -r requirements.txt
pip install PyYAML scikit-image pyarrow requests
```

### B. Verify & Evaluate Co-Transformers Locally
```bash
# 1. Fetch Columbia & COVERAGE benchmarks into datasets/
python prepare_datasets.py

# 2. Verify architecture, FLOPs, and checkpoint loading (requires pretrained/ & ckpt/)
python verify_model.py
python test_complexity.py --model CoTransformers --test_batch_size 1 --edge_mask_width 7 --image_size 512 --if_resizing

# 3. Evaluate & generate 4-panel qualitative heatmaps
python run_evaluation.py --max_samples 30 --batch_size 4
```

### C. Run the MMID-v2 Dataset Builder Locally (CPU)
```bash
python MMID_v2_Dataset/builder/run_pipeline.py --profile pilot
```
To read `masks/multiclass_latest/*.png` preserving exact integer class IDs `{0, 1, 2, 3, 4}` alongside the embedded viewer color palette:
```python
import numpy as np
from PIL import Image
label_mask = np.array(Image.open("MMID_v2_Dataset/data/masks/multiclass_latest/mmid2_000010.png"), dtype=np.uint8)
```

### D. Run Phase 2 / Phase 3 on Google Colab GPU
1. Package the lightweight bundle: `python MMID_v2_Dataset/builder/package_for_colab.py`
2. Open `MMID_v2_Dataset/builder/colab_sam_and_inpaint.ipynb` in Google Colab (`T4 GPU`), set `PROFILE = 'pilot'` or `'production'`, and run **Runtime → Run all**.
3. Import generated Colab archives back locally:
   ```bash
   python MMID_v2_Dataset/builder/sync_from_colab.py --zip path/to/mmid_v2_colab_outputs_pilot.zip
   ```

---

## 5. Future Work & Roadmap

- **Phase 3 — Full-Scale Production Dataset (`6,000+` Images):**
  - Switch `PROFILE = 'production'` in `colab_sam_and_inpaint.ipynb` (with scaled `MAX_AI_INPAINT_ITEMS`), expanding authentic sources across additional high-resolution domains (e.g., `DIV2K` / `RAISE` / full COCO) with full SAM segmentation and LaMa + Diffusion removal pools.
- **Training & Benchmarking Co-Transformers on MMID-v2:**
  - Train and benchmark `Co-Transformers` and baseline IMDL models (`IMDL-BenCo`) on `MMID_v2_Dataset/data/imdl_manifests/` using `CoTransformers_Cloud_GPU_Training_and_Reproduction.ipynb`, evaluating:
    - False-positive stability on `0`-edit authentic controls under benign global post-processing (`global_postproc`),
    - Robustness on wild `degraded/` mirrors (`test_in_domain_degraded.json`),
    - Cross-camera and unseen-mechanism generalization (`test_ood.json` / `test_ood_degraded.json`), and
    - Scale-stratified localization performance specifically on `micro` ($0.05\%\text{–}0.5\%$) tampered regions.
- **Multi-Task & Overlapping Forensics Extensions:**
  - Extend the prediction head beyond flat binary/single-label segmentation to leverage `dataset_manifest.json`'s per-step masks (`masks/steps/`), per-step edges (`masks/edges/steps/`), and copy-move `pair_id` (`source` vs. `target`) supervision for overlapping edit decomposition and source-vs-target disambiguation.
- **Complete 5-Benchmark Protocol-CAT Training:**
  - Execute the full 200-epoch Protocol-CAT training and complete 5-benchmark GPU evaluation (`Columbia`, `COVERAGE`, `CASIAv1`, `NIST16`, `AutoSplice`) via [`CoTransformers_Cloud_GPU_Training_and_Reproduction.ipynb`](CoTransformers_Cloud_GPU_Training_and_Reproduction.ipynb).

---

## 6. Paper Reference & Acknowledgements

This project builds upon the **Co-Transformers** architecture (AAAI 2026) and the **IMDL-BenCo** framework:

```bibtex
@inproceedings{zhang2026collaborative,
  title={Collaborative Transformers with Multi-Level Forensic Attention for Image Manipulation Localization},
  author={Zhang, Jiwei and Feng, Wenbo and Wang, Siwei and Kou, Feifei and Yu, Haoyang and Niu, Shaozhang},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  number={15},
  pages={12556--12563},
  year={2026},
  doi={10.1609/aaai.v40i15.38250}
}
```
