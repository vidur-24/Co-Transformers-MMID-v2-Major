import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from IMDLBenCo.datasets import JsonDataset
from IMDLBenCo.evaluation import PixelF1
from cotransformer import CoTransformers

class PermutePixelF1(PixelF1):
    def __init__(self, threshold=0.5):
        super().__init__(threshold=threshold, mode="double")
        self.name = "permute_f1"
        self.desc = "permute_f1"

def evaluate_dataset(model, json_path, dataset_name, device, batch_size=4, max_samples=None):
    print(f"\n==========================================")
    print(f"Evaluating Co-Transformers on {dataset_name}")
    print(f"Dataset path: {json_path}")
    print(f"==========================================")
    
    dataset = JsonDataset(
        path=json_path,
        is_padding=False,
        is_resizing=True,
        output_size=(512, 512),
        edge_width=7
    )
    
    if max_samples and max_samples < len(dataset):
        # Sample tampered images first since localization pixel-F1 evaluates on tampered images
        tampered_indices = [i for i in range(len(dataset)) if getattr(dataset, 'gt_path', [None]*len(dataset))[i] != "Negative"]
        if len(tampered_indices) >= max_samples:
            indices = tampered_indices[:max_samples]
        else:
            indices = list(range(max_samples))
        dataset = torch.utils.data.Subset(dataset, indices)
        print(f"Evaluating on {len(indices)} tampered samples.")
    else:
        print(f"Total samples: {len(dataset)}")
        
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    std_f1_evaluator = PixelF1(threshold=0.5, mode="origin")
    perm_f1_evaluator = PermutePixelF1(threshold=0.5)
    
    total_std_f1 = 0.0
    total_perm_f1 = 0.0
    total_count = 0
    
    # Store samples for qualitative visualization
    saved_visuals = []
    
    model.eval()
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader, desc=f"Testing {dataset_name}")):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            edge_masks = batch['edge_mask'].to(device) if 'edge_mask' in batch else torch.zeros_like(masks)
            
            output = model(images, masks, edge_masks)
            pred_mask = output['pred_mask']
            
            # Evaluate standard F1
            std_f1_batch = std_f1_evaluator.batch_update(predict=pred_mask, mask=masks)
            # Evaluate permute F1
            perm_f1_batch = perm_f1_evaluator.batch_update(predict=pred_mask, mask=masks)
            
            bs = images.size(0)
            total_std_f1 += torch.sum(std_f1_batch).item()
            total_perm_f1 += torch.sum(perm_f1_batch).item()
            total_count += bs
            
            # Save up to 5 visual examples per dataset
            if len(saved_visuals) < 5:
                for i in range(bs):
                    if len(saved_visuals) < 5 and batch['label'][i].item() == 1:
                        # Denormalize image for visualization
                        img_np = images[i].permute(1, 2, 0).cpu().numpy()
                        # normalize to 0-1 if needed
                        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)
                        gt_np = masks[i, 0].cpu().numpy()
                        pred_np = pred_mask[i, 0].cpu().numpy()
                        name = batch['name'][i] if 'name' in batch else f"sample_{batch_idx}_{i}"
                        saved_visuals.append({
                            'name': name,
                            'image': img_np,
                            'gt': gt_np,
                            'pred': pred_np
                        })
                        
    avg_std_f1 = total_std_f1 / total_count
    avg_perm_f1 = total_perm_f1 / total_count
    
    print(f"\n--- {dataset_name} Results ---")
    print(f"Samples evaluated: {total_count}")
    print(f"Pixel F1 (Standard):  {avg_std_f1:.4f}")
    print(f"Permute F1 (Double):  {avg_perm_f1:.4f}")
    
    return {
        'dataset': dataset_name,
        'count': total_count,
        'f1': avg_std_f1,
        'permute_f1': avg_perm_f1,
        'visuals': saved_visuals
    }

def save_visual_comparisons(visual_results, output_dir="visualizations"):
    os.makedirs(output_dir, exist_ok=True)
    print(f"\nSaving qualitative visualizations to {output_dir}/...")
    
    for ds_res in visual_results:
        ds_name = ds_res['dataset']
        visuals = ds_res['visuals']
        
        for idx, item in enumerate(visuals):
            fig, axes = plt.subplots(1, 4, figsize=(16, 4))
            
            # 1. Tampered Image
            axes[0].imshow(item['image'])
            axes[0].set_title("Tampered Image", fontsize=12)
            axes[0].axis('off')
            
            # 2. Ground Truth
            axes[1].imshow(item['gt'], cmap='gray')
            axes[1].set_title("Ground Truth Mask", fontsize=12)
            axes[1].axis('off')
            
            # 3. Model Prediction (Probability Map)
            im3 = axes[2].imshow(item['pred'], cmap='jet', vmin=0, vmax=1)
            axes[2].set_title("Co-Transformers (Heatmap)", fontsize=12)
            axes[2].axis('off')
            plt.colorbar(im3, ax=axes[2], fraction=0.046, pad=0.04)
            
            # 4. Binary Decision (Threshold 0.5)
            binary_pred = (item['pred'] > 0.5).astype(np.float32)
            axes[3].imshow(binary_pred, cmap='gray')
            axes[3].set_title("Prediction (Thresh 0.5)", fontsize=12)
            axes[3].axis('off')
            
            plt.tight_layout()
            save_path = os.path.join(output_dir, f"{ds_name}_sample_{idx+1}.png")
            plt.savefig(save_path, dpi=200, bbox_inches='tight')
            plt.close()
            print(f"Saved: {save_path}")

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Co-Transformers Benchmark Evaluation")
    parser.add_argument('--max_samples', type=int, default=30, help="Max samples per dataset (0 for all)")
    parser.add_argument('--batch_size', type=int, default=4, help="Batch size for evaluation")
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Running evaluation on device: {device}")
    
    # Load model
    print("Loading Co-Transformers model...")
    model = CoTransformers(
        segformer_pretrain_path='pretrained/mit_b3.pth',
        noiseprint_path='pretrained/noiseprint.pth'
    )
    
    ckpt_path = 'ckpt/cotransformers-104.pth'
    print(f"Loading checkpoint from {ckpt_path}...")
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state_dict = ckpt['model'] if 'model' in ckpt else ckpt
    cleaned_state_dict = { (k[7:] if k.startswith('module.') else k): v for k, v in state_dict.items() }
    model.load_state_dict(cleaned_state_dict, strict=False)
    model.to(device)
    model.eval()
    
    # Load test datasets json
    test_json_file = "test_datasets_local.json"
    if not os.path.exists(test_json_file):
        print(f"Error: {test_json_file} does not exist yet. Please run prepare_datasets.py first.")
        return
        
    with open(test_json_file, "r") as f:
        datasets_dict = json.load(f)
        
    max_s = None if args.max_samples <= 0 else args.max_samples
    all_results = []
    for name, path in datasets_dict.items():
        if os.path.exists(path):
            res = evaluate_dataset(model, path, name, device, batch_size=args.batch_size, max_samples=max_s)
            all_results.append(res)
            
    # Save visualizations
    save_visual_comparisons(all_results)
    
    # Save evaluation summary table
    summary_path = "evaluation_results.json"
    clean_summary = [
        {
            'dataset': r['dataset'],
            'samples': r['count'],
            'f1': round(r['f1'], 4),
            'permute_f1': round(r['permute_f1'], 4)
        }
        for r in all_results
    ]
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(clean_summary, f, indent=2)
    print(f"\nEvaluation summary saved to {summary_path}")
    
    # Print formatted comparison table
    print("\n" + "=" * 80)
    print("REPRODUCTION RESULTS VS PAPER / OFFICIAL RELEASE")
    print("=" * 80)
    print(f"{'Dataset':<12} | {'Reproduced F1 / Perm-F1':<25} | {'Paper (Table 1)':<20} | {'Official README':<20}")
    print("-" * 80)
    
    paper_refs = {
        'Columbia': '0.9412 / 0.9863',
        'coverage': '0.6344 / 0.6770',
        'NIST16': '0.4256 / 0.4698',
        'CASIAv1': '0.8074 / 0.8198',
        'AutoSplice': '0.4276 / 0.6863'
    }
    readme_refs = {
        'Columbia': '0.9561 / 0.9898',
        'coverage': '0.6543 / 0.6960',
        'NIST16': '0.4551 / 0.4994',
        'CASIAv1': '0.8548 / 0.8642',
        'AutoSplice': '0.5360 / 0.6906'
    }
    
    for r in clean_summary:
        ds = r['dataset']
        rep_str = f"{r['f1']:.4f} / {r['permute_f1']:.4f}"
        p_ref = paper_refs.get(ds, 'N/A')
        r_ref = readme_refs.get(ds, 'N/A')
        print(f"{ds:<12} | {rep_str:<25} | {p_ref:<20} | {r_ref:<20}")
    print("=" * 80)

if __name__ == '__main__':
    main()
