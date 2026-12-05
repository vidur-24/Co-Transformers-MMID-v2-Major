# MMID-v2: Automated Multi-Manipulation Dataset Specification & Build Plan

> **Strict Workspace Boundary Rule:** ALL development for this dataset—including automation scripts, configurations, downloaded source caches, intermediate object masks, generated images, ground-truth masks, QA sheets, Colab notebooks, and manifest files—MUST remain **strictly inside `MMID_v2_Dataset/`** within `c:\Users\duavi\Downloads\Forgery Major`. Existing project files and folders outside `MMID_v2_Dataset/` (such as `datasets/Columbia` and `datasets/COVERAGE`) may only be **read**, never modified or written to.

---

## 1. Purpose & Problems Addressed
This document specifies the automated construction of **MMID-v2**, a next-generation image manipulation classification and localization dataset designed to overcome the structural, annotation, and realism limitations identified in **MMID** (*ALL-IN-ONE: Divide-and-Conquer Strategy for Multi-Manipulation Image Classification and Localization*, IEEE TCSVT 2026) and its accompanying `Syn` / `SMID` datasets.

### Key Drawbacks Resolved
1. **Single-Parent Domain Bias:** MMID uses only MS COCO images, and `Syn` maps each manipulation class to a different source dataset (COCO scripts vs. BusterNet vs. DEFACTO). **MMID-v2** enforces *multi-domain sourcing* where every domain contributes evenly across all manipulation types and edit counts.
2. **Zero Authentic Controls & Binary Cardinality Gap:** MMID contains only 2–3 edits/image (`0` authentic images, `0` single-edit images). **MMID-v2** spans balanced cardinalities (`0`, `1`, `2`, and `3–4` edits/image) from the exact same base pools and unified export pipeline.
3. **Flat Exclusive Mask Limitation (No Overlapping / Sequential Edits):** MMID uses a single 4-class mask (`{0,1,2,3}`), making it impossible to represent stacked edits on the same pixels (e.g., *Splice $\to$ Color Edit*, or *Splice $\to$ Partial Removal*). **MMID-v2** records **per-step lossless masks + ordered provenance JSON**.
4. **Copy-Move Source vs. Target Ambiguity:** MMID merges source and target regions under one label. **MMID-v2** stores separate `source` and `target` masks linked by a shared `pair_id`.
5. **Local Color / Appearance Edits:** Adds explicit support for object-level recoloring/tone/lighting edits while cleanly separating *local masked color edits* (tampered) from *global benign color adjustments* (logged metadata, not tampered).
6. **Minute / Micro Objects (Difficult for Naked-Eye Assessment):** Avoids post-hoc eyeballed mask drawing completely by extracting layer/operation masks during synthesis, enforcing a physical minimum size floor ($\ge 12\times 12$ px at native resolution; no destructive $256\times 256$ pre-resizing), stratifying by area-ratio tiers (`micro`, `small`, `medium`, `large`), and generating 4-panel zoomed-crop + amplified-diff QA sheets.
7. **Manual-Only Bottleneck:** Replaces manual Photoshop work with a **100% automated Python + Colab GPU hybrid pipeline**.

---

## 2. Workspace & Hardware Context
From existing project documentation in the parent repository (`../PROJECT_STATUS.md`, `../DATASET_GUIDE.md`, `../requirements.txt`, `../prepare_datasets.py`):
- **Local Machine:** Intel i5-11300H CPU, 8GB RAM, Intel Iris Xe graphics (no local CUDA GPU), Python 3.12.1.
- **Installed Core Packages:** `torch>=2.0.0`, `torchvision>=0.15.0`, `imdlbenco>=0.1.45`, `timm>=0.9.0`, `albumentations>=1.3.0`, `opencv-python>=4.7.0`, `pandas>=2.0.0`, `pillow>=9.0.0`, `matplotlib>=3.7.0`, `tqdm>=4.65.0`, `scikit-learn>=1.2.0`, `scipy>=1.10.0`, `huggingface-hub>=0.20.0`.
- **Existing Read-Only Local Authentic Sources:**
  - `../datasets/Columbia` (`../datasets/Columbia.json`, 363 samples: 180 spliced, 183 authentic)
  - `../datasets/COVERAGE` (`../datasets/coverage.json`, 200 samples: 100 copy-move, 100 authentic)
- **Cloud Compute:** Google Colab GPU (similar to `../CoTransformers_Cloud_GPU_Training_and_Reproduction.ipynb`) for heavy AI stages (SAM object segmentation and LaMa / Diffusion inpainting).

### Compute Split Strategy
- **Local CPU Pipeline:** Source downloading/indexing (into `MMID_v2_Dataset/cache/`), COCO polygon parsing, scripted Splicing (Poisson/feathered/cut), Copy-Move, classical Removal (`cv2.inpaint`), Local Color Edits (HSV/LAB + $\Delta E_{ab}$ verification), unified clean/degraded export, automated QA checks, 4-panel QA sheets, Union-Find anti-leakage splits, and manifest compilation.
- **Colab GPU Notebook (`MMID_v2_Dataset/builder/colab_sam_and_inpaint.ipynb`):** Batch object extraction via **SAM / FastSAM** on unannotated domains (e.g., RAISE/DIV2K/Columbia) and **LaMa / Stable Diffusion Inpainting** for modern AI removal & hybrid manipulations.

---

## 3. Taxonomy & Multi-Layer Ground Truth Schema

### Manipulation Categories
| Class ID | Name | Role / Sub-type Metadata | Description |
| :--- | :--- | :--- | :--- |
| `0` | `pristine` | — | Unmodified pixels |
| `1` | `splicing` | `donor_source_id`, `blending_mode` (`poisson` \| `alpha` \| `hard`) | Object/region pasted from a different image |
| `2` | `copy_move` | `role` (`source` \| `target`), `pair_id`, `transform` | Cloned region within the same image |
| `3` | `removal` | `mechanism` (`cv2_telea` \| `cv2_ns` \| `lama` \| `sd_inpaint`) | Object erased and filled via classical or AI inpainting |
| `4` | `color_edit` | `edit_kind` (`hue` \| `saturation` \| `brightness_gamma` \| `tint`), `mean_delta_E` | Localized, object-masked appearance/color change |

### Size Stratification Tiers (at Native Resolution)
Every edit step computes `area_ratio = edited_pixels / (H * W)` and bounding box `(x, y, w, h)`:
- **Minimum floor:** Reject any edit step with $\min(w, h) < 12$ px or `area_ratio < 0.0005` ($0.05\%$) to prevent sub-forensic noise.
- **`micro`:** $0.05\% \le \text{area\_ratio} < 0.5\%$ (hard/tiny objects benchmark)
- **`small`:** $0.5\% \le \text{area\_ratio} < 2\%$
- **`medium`:** $2\% \le \text{area\_ratio} < 10\%$
- **`large`:** $\text{area\_ratio} \ge 10\%$

### Color Edit Verification Rule (Local vs. Global)
- **Global benign adjustments** (applied equally across `0`-edit authentic controls and tampered images) are recorded in `global_postproc` and **never** added to spatial masks.
- **Local color edits** apply HSV/LAB shifts through a feathered object mask, then compute CIELAB perceptual color difference $\Delta E_{ab}(I_{t-1}, I_t)$ pixel-wise inside the mask:
  - Step mask retains pixels inside the object mask where $\Delta E_{ab} > \tau$ (default $\tau = 4.0$).
  - Automated gatekeeper verifies `mean_delta_E >= 10.0` (auto-retries with stronger shift or higher-saturation object if too faint).

### Isolated Folder Layout (`MMID_v2_Dataset/`)
Everything for building, caching, testing, and storing the dataset stays inside `MMID_v2_Dataset/`:

```text
MMID_v2_Dataset/
├── MMID_V2_PLAN.md                 # This specification document
├── builder/                        # All automation scripts, config & Colab notebook
│   ├── config.yaml
│   ├── 01_fetch_sources.py
│   ├── 02_extract_objects.py
│   ├── 03_synthesize_edits.py
│   ├── 04_postproc_and_qa.py
│   ├── 05_compile_splits.py
│   └── colab_sam_and_inpaint.ipynb
├── cache/                          # Downloaded raw subsets, source index & object mask cache
│   ├── sources_raw/
│   ├── objects_cache/
│   └── sources_index.json
└── data/                           # Final generated dataset outputs
    ├── images/
    │   ├── clean/                  # Native-resolution final images (0, 1, 2, 3+ edits via identical export)
    │   └── degraded/               # Optional wild-degraded mirrors (multi-JPEG, resize, blur, noise)
    ├── masks/
    │   ├── binary/                 # Composite 0/255 binary masks (IMDL-BenCo compatible)
    │   ├── multiclass_latest/      # Flat latest-edit class ID mask (for legacy single-label baselines)
    │   ├── steps/                  # Lossless per-step masks: <image_id>_s1_<type>.png (or _src / _tgt)
    │   └── edges/
    │       ├── composite/          # Ground-truth boundary edges of composite mask (e.g., for Dice/PEG edge supervision)
    │       └── steps/              # Per-step boundary edges (preserves internal borders on overlapping edits & src/tgt pairs)
    ├── qa_sheets/                  # Auto-generated 4-panel visual QA grids (Full | Zoomed Before/After | 10x Diff | Mask)
    ├── annotations/
    │   └── dataset_manifest.json   # Full provenance, overlaps, size tiers, mechanisms, splits
    └── imdl_manifests/
        ├── train.json              # [img_path, mask_path | "Negative"]
        ├── val.json
        ├── test_in_domain.json
        └── test_ood.json
```

### Master Manifest Entry Schema (`MMID_v2_Dataset/data/annotations/dataset_manifest.json`)
```json
{
  "image_id": "mmid2_000042",
  "image_path": "MMID_v2_Dataset/data/images/clean/mmid2_000042.png",
  "degraded_path": "MMID_v2_Dataset/data/images/degraded/mmid2_000042.jpg",
  "source_domain": "coco_2017",
  "base_source_ids": ["coco_000123", "coco_000987"],
  "split": "train",
  "resolution": [1024, 768],
  "num_edits": 2,
  "has_overlap": true,
  "composite_mask_path": "MMID_v2_Dataset/data/masks/binary/mmid2_000042.png",
  "composite_edge_path": "MMID_v2_Dataset/data/masks/edges/composite/mmid2_000042.png",
  "global_postproc": ["jpeg_q92"],
  "steps": [
    {
      "step": 1,
      "type": "splicing",
      "mechanism": "poisson_blend",
      "mask_path": "MMID_v2_Dataset/data/masks/steps/mmid2_000042_s1_splicing.png",
      "edge_path": "MMID_v2_Dataset/data/masks/edges/steps/mmid2_000042_s1_splicing.png",
      "overlaps_with_steps": [],
      "area_ratio": 0.031,
      "scale_tier": "medium",
      "bbox": [310, 220, 140, 175]
    },
    {
      "step": 2,
      "type": "color_edit",
      "mechanism": "lab_hue_shift",
      "mask_path": "MMID_v2_Dataset/data/masks/steps/mmid2_000042_s2_color_edit.png",
      "edge_path": "MMID_v2_Dataset/data/masks/edges/steps/mmid2_000042_s2_color_edit.png",
      "overlaps_with_steps": [1],
      "mean_delta_E": 22.4,
      "area_ratio": 0.027,
      "scale_tier": "medium",
      "bbox": [312, 224, 134, 168]
    }
  ]
}
```

---

## 4. Automated Pipeline Architecture (`MMID_v2_Dataset/builder/`)

1. **`MMID_v2_Dataset/builder/config.yaml`**
   - Defines target counts per cardinality (`25%` 0-edit authentic, `25%` 1-edit, `30%` 2-edit, `20%` 3–4 edits), overlap ratio (`~35%` of multi-edit samples), size tier floors, $\Delta E$ thresholds, and split ratios.
2. **`MMID_v2_Dataset/builder/01_fetch_sources.py`**
   - Reads authentic images from `datasets/Columbia` & `datasets/COVERAGE` (read-only) and downloads/caches multi-domain pools into `MMID_v2_Dataset/cache/sources_raw/`, building `MMID_v2_Dataset/cache/sources_index.json` with `source_id`, `domain`, and resolution.
3. **`MMID_v2_Dataset/builder/02_extract_objects.py` (+ `colab_sam_and_inpaint.ipynb`)**
   - Extracts object masks from COCO polygons locally into `MMID_v2_Dataset/cache/objects_cache/`, or imports SAM/FastSAM masks generated on Colab for unannotated domains. Filters and tags masks by size tier.
4. **`MMID_v2_Dataset/builder/03_synthesize_edits.py`**
   - Runs the sequential multi-step engine (`splicing`, `copy_move` with paired `source`/`target` masks, `removal` via classical/AI, `color_edit` with $\Delta E$ verification).
   - Supports **controlled overlap mode** (explicitly forcing Step $t+1$ onto Step $t$'s object/bbox) and **disjoint mode** (bounding-box IoU $= 0$).
5. **`MMID_v2_Dataset/builder/04_postproc_and_qa.py`**
   - Exports all images (`0`-edit authentic controls and tampered outputs) into `MMID_v2_Dataset/data/images/clean/` through an identical saving & optional benign global post-processing pipeline to prevent file-header/compression leakage.
   - Generates `MMID_v2_Dataset/data/images/degraded/` variants (random JPEG compression, resize-down/up, Gaussian blur, noise).
   - **Automated Ground-Truth Edge Generation:** Automatically computes binary boundary edge masks from every per-step mask (`masks/edges/steps/`) and from the composite binary mask (`masks/edges/composite/`, and union of step edges so internal overlap boundaries are preserved), using morphological boundary extraction (`dilate(M) - erode(M)` / `M - erode(M)`) with scale-aware kernel width (thin `1–3 px` boundary so `micro` objects keep distinct interior vs. edge pixels, and all-zero masks for `0`-edit authentic controls).
   - Enforces automated QA gatekeepers (non-empty masks/edges, $\Delta E$ / L1 diff verification, min pixel floor) and saves 4-panel zoomed QA preview sheets to `MMID_v2_Dataset/data/qa_sheets/`.
6. **`MMID_v2_Dataset/builder/05_compile_splits.py`**
   - Uses Union-Find (Connected Components) on `base_source_ids` so no base or donor image leaks across `train`, `val`, `test_in_domain`, and `test_ood` (held-out domain/mechanism).
   - Writes `MMID_v2_Dataset/data/annotations/dataset_manifest.json` and `MMID_v2_Dataset/data/imdl_manifests/*.json` compatible with IMDL-BenCo `JsonDataset`.

---

## 5. Execution Phases

- **Phase 1 — CPU Pilot (50–100 Images, Zero GPU Needed):**
  - Build scripts inside `MMID_v2_Dataset/builder/` using read-only local `Columbia`/`COVERAGE` authentic images + a cached COCO subset (in `MMID_v2_Dataset/cache/`) + classical OpenCV blending/inpainting/color edits.
  - Validate per-step overlapping masks, copy-move source/target pairs, $\Delta E$ color-edit masks, `micro` tier stratification, 0% source-ID leakage, and inspect 4-panel QA sheets in `MMID_v2_Dataset/data/qa_sheets/`.
- **Phase 2 — Colab GPU Integration:**
  - Create `MMID_v2_Dataset/builder/colab_sam_and_inpaint.ipynb` to extract SAM/FastSAM masks on non-COCO domains and generate LaMa / Diffusion inpainting pools, storing results strictly inside `MMID_v2_Dataset/`.
- **Phase 3 — Full-Scale Production Build:**
  - Scale to full target count (e.g., 5,000–10,000+ images) inside `MMID_v2_Dataset/data/` balanced across domains, cardinalities (`0, 1, 2, 3–4`), mechanisms (classical + AI), size tiers, and clean/degraded mirrors.
