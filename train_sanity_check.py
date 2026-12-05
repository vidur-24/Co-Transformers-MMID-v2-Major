import os
import torch
import torch.nn as nn
from cotransformer import CoTransformers
from torch.optim import AdamW

def run_sanity_check_training():
    print("=" * 60)
    print("Co-Transformers Sanity-Check Training Experiment")
    print("=" * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Executing on device: {device}")
    
    # Initialize model
    print("\n1. Initializing Co-Transformers with pretrained backbones...")
    model = CoTransformers(
        segformer_pretrain_path='pretrained/mit_b3.pth',
        noiseprint_path='pretrained/noiseprint.pth',
        nclass=1
    )
    model.to(device)
    model.train()
    
    # Optimizer and loss matching AAAI-26 paper specification:
    # "We use the AdamW optimizer and set the weight decay to 0.05... initial lr 1e-4"
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-4,
        weight_decay=0.05
    )
    
    print("\n2. Creating synthetic training batch with tampering patterns...")
    # Batch size 2, 512x512
    batch_size = 2
    dummy_images = torch.randn(batch_size, 3, 512, 512, device=device)
    dummy_masks = torch.zeros(batch_size, 1, 512, 512, device=device)
    # Add a tampered rectangular region
    dummy_masks[0, 0, 100:250, 150:350] = 1.0
    dummy_masks[1, 0, 200:400, 200:400] = 1.0
    
    # Create corresponding edge masks (width 7)
    dummy_edge_masks = torch.zeros_like(dummy_masks)
    dummy_edge_masks[0, 0, 96:104, 150:350] = 1.0
    dummy_edge_masks[0, 0, 246:254, 150:350] = 1.0
    dummy_edge_masks[0, 0, 100:250, 146:154] = 1.0
    dummy_edge_masks[0, 0, 100:250, 346:354] = 1.0
    
    print("\n3. Running 5 optimization steps to verify gradient backpropagation & loss convergence...")
    losses = []
    for step in range(1, 6):
        optimizer.zero_grad()
        output = model(dummy_images, dummy_masks, dummy_edge_masks)
        loss = output['backward_loss']
        loss.backward()
        
        # Check gradient norm
        total_grad_norm = 0.0
        for p in model.parameters():
            if p.grad is not None:
                total_grad_norm += p.grad.data.norm(2).item() ** 2
        total_grad_norm = total_grad_norm ** 0.5
        
        optimizer.step()
        loss_val = loss.item()
        losses.append(loss_val)
        
        p_loss = output['visual_loss']['pixel_loss'].item()
        e_loss = output['visual_loss']['edge_loss'].item()
        print(f"Step {step:02d} | Total Loss: {loss_val:.4f} (Pixel: {p_loss:.4f}, Edge: {e_loss:.4f}) | Grad Norm: {total_grad_norm:.4f}")
        
    assert losses[-1] < losses[0], f"Expected loss to decrease: start={losses[0]:.4f}, end={losses[-1]:.4f}"
    print(f"\n[SUCCESS] Loss successfully decreased from {losses[0]:.4f} to {losses[-1]:.4f} (-{losses[0]-losses[-1]:.4f})")
    
    # Save sanity check checkpoint
    os.makedirs("ckpt", exist_ok=True)
    save_path = "ckpt/sanity_check.pth"
    torch.save({
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'step': 5,
        'loss': losses[-1]
    }, save_path)
    print(f"[SUCCESS] Checkpoint saved successfully to {save_path} ({os.path.getsize(save_path)/(1024*1024):.1f} MB)")
    
    # Verify reloading
    reloaded = torch.load(save_path, map_location='cpu')
    assert 'model' in reloaded and 'optimizer' in reloaded
    print("[SUCCESS] Checkpoint verified and loaded successfully!")
    print("=" * 60)

if __name__ == '__main__':
    run_sanity_check_training()
