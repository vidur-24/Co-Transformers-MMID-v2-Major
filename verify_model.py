import torch
import sys
from cotransformer import CoTransformers

def test_model_init():
    print("=== Testing CoTransformers Instantiation ===")
    try:
        model = CoTransformers(
            segformer_pretrain_path='pretrained/mit_b3.pth',
            noiseprint_path='pretrained/noiseprint.pth',
        )
        print("Model initialized successfully!")
    except Exception as e:
        print(f"Error initializing model: {e}")
        import traceback
        traceback.print_exc()
        return None

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params / 1e6:.2f} M (Paper Table 3 reports 174 M)")
    print(f"Trainable parameters: {trainable_params / 1e6:.2f} M")

    # Load checkpoint
    print("\n=== Testing Checkpoint Loading ===")
    ckpt_path = 'ckpt/cotransformers-104.pth'
    try:
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        state_dict = ckpt['model'] if 'model' in ckpt else ckpt
        # handle DDP prefix if present
        cleaned_state_dict = {}
        for k, v in state_dict.items():
            k_clean = k[7:] if k.startswith('module.') else k
            cleaned_state_dict[k_clean] = v
        missing, unexpected = model.load_state_dict(cleaned_state_dict, strict=False)
        print(f"Checkpoint loaded! Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")
        if len(missing) > 0:
            print("Missing sample:", missing[:5])
        if len(unexpected) > 0:
            print("Unexpected sample:", unexpected[:5])
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        import traceback
        traceback.print_exc()

    # Forward pass sanity check
    print("\n=== Testing Forward Pass Sanity Check ===")
    model.eval()
    dummy_img = torch.randn(1, 3, 512, 512)
    dummy_mask = torch.zeros(1, 1, 512, 512)
    dummy_edge = torch.zeros(1, 1, 512, 512)

    with torch.no_grad():
        try:
            output = model(dummy_img, dummy_mask, dummy_edge)
            print("Forward pass successful!")
            print(f"Loss keys: {list(output.keys())}")
            print(f"Pred mask shape: {output['pred_mask'].shape}, min: {output['pred_mask'].min():.4f}, max: {output['pred_mask'].max():.4f}")
            print(f"Loss value: {output['backward_loss'].item():.4f}")
        except Exception as e:
            print(f"Error in forward pass: {e}")
            import traceback
            traceback.print_exc()
            return None

    return model

if __name__ == '__main__':
    test_model_init()
