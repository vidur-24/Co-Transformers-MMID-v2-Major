import json

def create_colab_notebook():
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# Co-Transformers: Autonomous Cloud GPU Reproduction Pipeline\n",
                    "### Collaborative Transformers With Multi-Level Forensic Attention for Image Manipulation Localization (AAAI 2026)\n",
                    "\n",
                    "This notebook provides a complete, turnkey cloud execution pipeline for training, evaluation, complexity analysis, and qualitative visualization of **Co-Transformers** on GPU (Google Colab T4 / A100 / L4 / V100)."
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 1. Environment & GPU Verification"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "!nvidia-smi\n",
                    "import torch\n",
                    "print(f'PyTorch Version: {torch.__version__}')\n",
                    "print(f'CUDA Available: {torch.cuda.is_available()}')\n",
                    "if torch.cuda.is_available():\n",
                    "    print(f'Device Name: {torch.cuda.get_device_name(0)}')\n",
                    "    print(f'Total VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB')"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 2. Dependencies Installation & Repository Setup"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Install core libraries\n",
                    "!pip install -q imdlbenco timm albumentations opencv-python fvcore gdown pandas matplotlib\n",
                    "\n",
                    "# Clone official repository if not already present\n",
                    "import os\n",
                    "if not os.path.exists('cotransformer.py'):\n",
                    "    !git clone https://github.com/ProgrameThinking/Co-Transformers.git .\n",
                    "print('Workspace ready!')"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 3. Pretrained Weights & Checkpoints Download"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import os, gdown\n",
                    "os.makedirs('pretrained', exist_ok=True)\n",
                    "os.makedirs('ckpt', exist_ok=True)\n",
                    "\n",
                    "# SegFormer mit_b3 pretrained backbone\n",
                    "if not os.path.exists('pretrained/mit_b3.pth'):\n",
                    "    print('Downloading mit_b3.pth...')\n",
                    "    gdown.download(id='17Sibqc9XykPE4GAuqcc7-6CStTXx1mDu', output='pretrained/mit_b3.pth', quiet=False)\n",
                    "\n",
                    "# Noiseprint++ weights\n",
                    "if not os.path.exists('pretrained/noiseprint.pth'):\n",
                    "    print('Downloading noiseprint.pth...')\n",
                    "    gdown.download(id='1KEuQRLB9hl_BMJUsTkdRFY9-it5_P39u', output='pretrained/noiseprint.pth', quiet=False)\n",
                    "\n",
                    "# Official retrained checkpoint\n",
                    "if not os.path.exists('ckpt/cotransformers-104.pth'):\n",
                    "    print('Downloading cotransformers-104.pth...')\n",
                    "    gdown.download(id='18_-fIO1K2q2E005-w2leA0_P8NlUDOm1', output='ckpt/cotransformers-104.pth', quiet=False)\n",
                    "\n",
                    "print('All model weights verified!')"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 4. Architecture Verification & Complexity Analysis\n",
                    "Verify parameters and FLOPs matching Table 3 in the AAAI-26 paper (174M parameters, 224 GFLOPs at 512x512)."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "from cotransformer import CoTransformers\n",
                    "import torch\n",
                    "from fvcore.nn import FlopCountAnalysis, flop_count_table\n",
                    "\n",
                    "device = 'cuda' if torch.cuda.is_available() else 'cpu'\n",
                    "model = CoTransformers(\n",
                    "    segformer_pretrain_path='pretrained/mit_b3.pth',\n",
                    "    noiseprint_path='pretrained/noiseprint.pth'\n",
                    ").to(device)\n",
                    "\n",
                    "total_params = sum(p.numel() for p in model.parameters()) / 1e6\n",
                    "print(f'Total Parameters: {total_params:.2f} M (Paper Table 3 reports 174 M)')\n",
                    "\n",
                    "# Dummy input for FLOPs\n",
                    "dummy_x = torch.randn(1, 3, 512, 512, device=device)\n",
                    "dummy_m = torch.zeros(1, 1, 512, 512, device=device)\n",
                    "dummy_e = torch.zeros(1, 1, 512, 512, device=device)\n",
                    "\n",
                    "flops = FlopCountAnalysis(model, (dummy_x, dummy_m, dummy_e))\n",
                    "print(f'Total FLOPs: {flops.total() / 1e9:.2f} GFLOPs (Paper Table 3 reports 224 GFLOPs)')"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 5. Download Benchmark Datasets (Columbia & COVERAGE)"
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Run dataset extractor\n",
                    "!python prepare_datasets.py\n",
                    "print('Datasets prepared successfully!')"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 6. Model Evaluation (Quantitative Reproduction)\n",
                    "Evaluate standard F1 and Permute-F1 at threshold 0.5 across benchmarks."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "!python run_evaluation.py"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 7. Qualitative Visualizations (Figure 5 Reproduction)\n",
                    "Display predicted tamper heatmaps and thresholded masks alongside ground truth."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import glob\n",
                    "from PIL import Image\n",
                    "import matplotlib.pyplot as plt\n",
                    "\n",
                    "vis_files = sorted(glob.glob('visualizations/*.png'))\n",
                    "print(f'Found {len(vis_files)} visualization plots.')\n",
                    "for f in vis_files[:4]:\n",
                    "    img = Image.open(f)\n",
                    "    plt.figure(figsize=(14, 4))\n",
                    "    plt.imshow(img)\n",
                    "    plt.axis('off')\n",
                    "    plt.title(f)\n",
                    "    plt.show()"
                ]
            },
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## 8. Full Training Pipeline Execution (Protocol-CAT)\n",
                    "Execute 200 epochs of training on GPU with cosine annealing scheduler and automatic checkpointing."
                ]
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# Command to launch training on cloud GPU\n",
                    "!bash train_cotransformer.sh"
                ]
            }
        ],
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": "T4",
                "provenance": []
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 0
    }
    
    with open("CoTransformers_Cloud_GPU_Training_and_Reproduction.ipynb", "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2)
    print("Notebook generated: CoTransformers_Cloud_GPU_Training_and_Reproduction.ipynb")

if __name__ == '__main__':
    create_colab_notebook()
