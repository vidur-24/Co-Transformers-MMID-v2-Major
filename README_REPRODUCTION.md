# Co-Transformers: Autonomous Reproduction & Execution Guide

This repository contains the complete autonomous reproduction suite for the AAAI 2026 paper:  
**"Collaborative Transformers With Multi-Level Forensic Attention for Image Manipulation Localization"**

---

## 1. Quick Start

### A. Environment Installation
Install all dependencies:
```bash
pip install -r requirements.txt
```

### B. Pretrained Weights & Checkpoints
Weights are pre-downloaded or can be fetched via:
```bash
python -c "import gdown, os; os.makedirs('pretrained', exist_ok=True); os.makedirs('ckpt', exist_ok=True); gdown.download(id='17Sibqc9XykPE4GAuqcc7-6CStTXx1mDu', output='pretrained/mit_b3.pth'); gdown.download(id='1KEuQRLB9hl_BMJUsTkdRFY9-it5_P39u', output='pretrained/noiseprint.pth'); gdown.download(id='18_-fIO1K2q2E005-w2leA0_P8NlUDOm1', output='ckpt/cotransformers-104.pth')"
```

---

## 2. Model Verification & Complexity Analysis

Verify model architecture, parameter count, and FLOPs matching Table 3 of the paper:
```bash
# Verify architecture and checkpoint loading:
python verify_model.py

# Calculate FLOPs and parameter breakdown:
python test_complexity.py --model CoTransformers --test_batch_size 1 --edge_mask_width 7 --image_size 512 --if_resizing
```
- **Total Parameters:** 171.75 M (Paper: 174 M)
- **Total FLOPs:** 223.92 GFLOPs (Paper: 224 GFLOPs)

---

## 3. Benchmark Dataset Download & Preparation

To download and extract the Columbia and COVERAGE benchmark datasets:
```bash
python prepare_datasets.py
```
This formats `datasets/Columbia.json` and `datasets/coverage.json` for IMDL-BenCo.

---

## 4. Run Quantitative Evaluation & Qualitative Visualizations

Evaluate the trained checkpoint across the benchmark datasets and output visual localization heatmaps:
```bash
python run_evaluation.py --max_samples 30 --batch_size 4
```
Outputs:
- Metric summary saved to `evaluation_results.json`
- Qualitative prediction images saved to `visualizations/`

---

## 5. Training Sanity-Check Experiment

Run an end-to-end training sanity-check verifying gradient backpropagation and loss reduction:
```bash
python train_sanity_check.py
```
- Verifies loss decreases across steps
- Saves checkpoint to `ckpt/sanity_check.pth`

---

## 6. Full Cloud GPU Execution (Google Colab)

For complete 200-epoch training and full benchmark evaluation on a cloud GPU:
Open and run **`CoTransformers_Cloud_GPU_Training_and_Reproduction.ipynb`** on Google Colab (compatible with free T4 GPU or A100 / L4).

---

## 7. Project Structure

```text
Forgery Major/
├── cotransformer.py               # Main CoTransformers model definition
├── models/
│   ├── hes_transformer.py        # Hierarchical Edge-Supervised Transformer
│   ├── cte_transformer.py        # Cross-trace Extraction Transformer
│   ├── noise_fusion.py           # Noise Fusion (SRM + Bayar + Noiseprint++)
│   ├── mlf_attn.py               # Multi-Level Forensic Attention
│   └── segformer.py              # SegFormer backbone
├── common/
│   ├── pred_head.py              # PredictionModule with Position/Channel attention
│   ├── layers.py                 # SRMFilter, BayarConv2d, DWConv
│   └── utils.py                  # Dice loss and SobelEdgeExtractor
├── ckpt/
│   ├── cotransformers-104.pth    # Official trained checkpoint (687.5 MB)
│   └── sanity_check.pth          # Locally trained checkpoint
├── pretrained/
│   ├── mit_b3.pth                # SegFormer pretrained backbone (178.4 MB)
│   └── noiseprint.pth            # Noiseprint weights (2.26 MB)
├── datasets/                     # Extracted benchmark datasets
├── visualizations/               # Generated qualitative localization maps
├── verify_model.py               # Architectural verification script
├── prepare_datasets.py           # Dataset acquisition and manifest generation
├── run_evaluation.py             # Evaluation & visualization script
├── train_sanity_check.py         # Training pipeline sanity check
├── CoTransformers_Cloud_GPU_Training_and_Reproduction.ipynb # Cloud GPU notebook
├── PROJECT_STATUS.md             # Persistent project status tracking
├── REPRODUCTION_REPORT.md        # Comprehensive research reproduction report
├── DATASET_GUIDE.md              # Dataset documentation
└── requirements.txt              # Environment dependencies
```
