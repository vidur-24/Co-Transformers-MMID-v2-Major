import os
import io
import json
import pandas as pd
from PIL import Image
from tqdm import tqdm

def prepare_columbia(output_base="datasets/Columbia"):
    print("=== Downloading and Preparing Columbia Dataset ===")
    url = "https://huggingface.co/datasets/ThaneJoss/Columbia/resolve/main/columbia/parquet/full-00000-of-00001.parquet"
    print(f"Reading parquet from {url}...")
    df = pd.read_parquet(url)
    print(f"Total rows: {len(df)}")
    
    json_records = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extracting Columbia"):
        sample_id = str(row['sample_id']).replace("\\", "/")
        if not sample_id.endswith(".png") and not sample_id.endswith(".jpg"):
            sample_id = f"{sample_id}.png"
            
        img_bytes = row['image']['bytes']
        img = Image.open(io.BytesIO(img_bytes))
        img_path = os.path.abspath(f"{output_base}/images/{sample_id}").replace("\\", "/")
        os.makedirs(os.path.dirname(img_path), exist_ok=True)
        img.save(img_path)
        
        if row['mask'] is not None and row['has_mask']:
            mask_bytes = row['mask']['bytes']
            mask = Image.open(io.BytesIO(mask_bytes))
            mask_path = os.path.abspath(f"{output_base}/masks/{sample_id}").replace("\\", "/")
            os.makedirs(os.path.dirname(mask_path), exist_ok=True)
            mask.save(mask_path)
            json_records.append([img_path, mask_path])
        else:
            json_records.append([img_path, "Negative"])
            
    json_path = os.path.abspath("datasets/Columbia.json").replace("\\", "/")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_records, f, indent=2)
    print(f"Columbia dataset saved: {len(json_records)} entries, manifest: {json_path}")
    return json_path

def prepare_coverage(output_base="datasets/COVERAGE"):
    print("=== Downloading and Preparing COVERAGE Dataset ===")
    url = "https://huggingface.co/datasets/ThaneJoss/COVERAGE/resolve/main/coverage/parquet/full-00000-of-00001.parquet"
    print(f"Reading parquet from {url}...")
    df = pd.read_parquet(url)
    print(f"Total rows: {len(df)}")
    
    json_records = []
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Extracting COVERAGE"):
        sample_id = str(row['sample_id']).replace("\\", "/")
        if not sample_id.endswith(".png") and not sample_id.endswith(".jpg"):
            sample_id = f"{sample_id}.png"
            
        img_bytes = row['image']['bytes']
        img = Image.open(io.BytesIO(img_bytes))
        img_path = os.path.abspath(f"{output_base}/images/{sample_id}").replace("\\", "/")
        os.makedirs(os.path.dirname(img_path), exist_ok=True)
        img.save(img_path)
        
        if row['mask'] is not None and row['has_mask']:
            mask_bytes = row['mask']['bytes']
            mask = Image.open(io.BytesIO(mask_bytes))
            mask_path = os.path.abspath(f"{output_base}/masks/{sample_id}").replace("\\", "/")
            os.makedirs(os.path.dirname(mask_path), exist_ok=True)
            mask.save(mask_path)
            json_records.append([img_path, mask_path])
        else:
            json_records.append([img_path, "Negative"])
            
    json_path = os.path.abspath("datasets/coverage.json").replace("\\", "/")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_records, f, indent=2)
    print(f"COVERAGE dataset saved: {len(json_records)} entries, manifest: {json_path}")
    return json_path

if __name__ == '__main__':
    os.makedirs("datasets", exist_ok=True)
    columbia_json = prepare_columbia()
    coverage_json = prepare_coverage()
    
    test_json = {
        "Columbia": columbia_json,
        "coverage": coverage_json
    }
    with open("test_datasets_local.json", "w", encoding="utf-8") as f:
        json.dump(test_json, f, indent=2)
    print("\nSaved test_datasets_local.json with Columbia and Coverage!")
