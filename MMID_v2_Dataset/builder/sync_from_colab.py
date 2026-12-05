"""Safely import Colab SAM/AI caches or compiled data archives back into MMID_v2_Dataset/."""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MMID_ROOT, load_config, read_json, resolve_mmid_path, write_json


def _safe_extract_zip(zip_path: Path) -> int:
    extracted = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        has_data = any(
            (n.replace("\\", "/").lstrip("/").removeprefix("MMID_v2_Dataset/")).startswith("data/")
            for n in zf.namelist()
        )
        if has_data:
            data_dir = resolve_mmid_path("data")
            if data_dir.exists():
                shutil.rmtree(data_dir)
                print(f"[sync_from_colab] Cleared previous {data_dir} before importing Colab data/ outputs.")

        for info in zf.infolist():
            if info.is_dir():
                continue
            raw_name = info.filename.replace("\\", "/").lstrip("/")
            if raw_name.startswith("MMID_v2_Dataset/"):
                rel = raw_name[len("MMID_v2_Dataset/") :]
            else:
                rel = raw_name
            if not rel or rel.startswith(".."):
                continue
            # Only import cache/sam_masks, cache/ai_inpaint, or data/ artifacts
            if not (
                rel.startswith("cache/sam_masks/")
                or rel.startswith("cache/ai_inpaint/")
                or rel.startswith("data/")
            ):
                continue
            target = resolve_mmid_path(rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_f, open(target, "wb") as dst_f:
                dst_f.write(src_f.read())
            extracted += 1
    return extracted


def _repair_local_paths(cfg: dict) -> None:
    ai_idx = resolve_mmid_path(cfg["ai_inpaint"]["index_path"])
    if ai_idx.exists():
        payload = read_json(ai_idx)
        for entry in payload.get("entries", []):
            name = Path(entry["inpainted_path"]).name
            entry["inpainted_path"] = f"cache/ai_inpaint/images/{name}"
        write_json(ai_idx, payload)
        print(f"[sync_from_colab] Verified {len(payload.get('entries', []))} portable AI inpaint cache entries.")

    imdl_dir = resolve_mmid_path(cfg["paths"]["imdl_manifests_dir"])
    if imdl_dir.exists():
        mmid_posix = MMID_ROOT.resolve().as_posix()
        repaired_manifests = 0
        for jf in sorted(imdl_dir.glob("*.json")):
            rows = read_json(jf)
            fixed_rows = []
            for img_p, mask_p in rows:
                if "MMID_v2_Dataset/" in img_p:
                    img_p = mmid_posix + "/" + img_p.split("MMID_v2_Dataset/", 1)[1]
                if mask_p != "Negative" and "MMID_v2_Dataset/" in mask_p:
                    mask_p = mmid_posix + "/" + mask_p.split("MMID_v2_Dataset/", 1)[1]
                fixed_rows.append([img_p, mask_p])
            write_json(jf, fixed_rows)
            repaired_manifests += 1
        print(f"[sync_from_colab] Normalized local paths in {repaired_manifests} IMDL-BenCo manifests.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Import Colab zip outputs cleanly into MMID_v2_Dataset/.")
    parser.add_argument("--zip", type=str, required=True, help="Path to downloaded mmid_v2_colab_outputs_*.zip")
    args = parser.parse_args()

    zip_path = Path(args.zip).resolve()
    if not zip_path.exists():
        raise FileNotFoundError(f"Zip archive not found: {zip_path}")

    cfg = load_config()
    count = _safe_extract_zip(zip_path)
    _repair_local_paths(cfg)
    print(f"[sync_from_colab] Extracted {count} files strictly into {MMID_ROOT}")


if __name__ == "__main__":
    main()
