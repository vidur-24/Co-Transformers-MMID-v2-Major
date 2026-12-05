import pandas as pd
import io
from PIL import Image

url = 'https://huggingface.co/datasets/ThaneJoss/Columbia/resolve/main/columbia/parquet/full-00000-of-00001.parquet'
df = pd.read_parquet(url)
print('df shape:', df.shape)
for i in range(len(df)):
    row = df.iloc[i]
    if row['mask'] is not None:
        img_bytes = row['image']['bytes']
        mask_bytes = row['mask']['bytes']
        img = Image.open(io.BytesIO(img_bytes))
        mask = Image.open(io.BytesIO(mask_bytes))
        print(f"Sample {i}: img size {img.size}, mode {img.mode}; mask size {mask.size}, mode {mask.mode}, label: {row['label']}, manipulation: {row['manipulation']}")
        break
