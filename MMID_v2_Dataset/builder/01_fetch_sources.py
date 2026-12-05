"""Stage 01: Fetch and index multi-domain authentic sources into MMID_v2_Dataset/cache/."""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    WORKSPACE_ROOT,
    load_config,
    read_json,
    resolve_mmid_path,
    resolve_read_only_path,
    write_json,
)


def _resolve_existing_dataset_img(img_path_str: str) -> Path | None:
    """Resolve local image path across Windows/Linux workspace moves."""
    p = Path(img_path_str)
    if p.exists():
        return p
    norm = img_path_str.replace("\\", "/")
    marker = "/datasets/"
    if marker in norm:
        rel_suffix = "datasets/" + norm.split(marker, 1)[1]
        cand = WORKSPACE_ROOT / rel_suffix
        if cand.exists():
            return cand
    return None


def _fetch_authentic_from_parquet(domain: str, parquet_url: str, ood_cameras: set[str]) -> List[Dict[str, Any]]:
    """Standalone fallback: cache authentic (has_mask==False) images into MMID_v2_Dataset/cache/sources_raw/."""
    raw_dir = resolve_mmid_path(f"cache/sources_raw/{domain}")
    raw_dir.mkdir(parents=True, exist_ok=True)
    meta_path = raw_dir / f"{domain}_meta.json"
    if meta_path.exists():
        cached = read_json(meta_path)
        if cached and all(Path(e["image_path"]).exists() for e in cached):
            print(f"[01_fetch] Reusing {len(cached)} cached {domain} authentic images from {raw_dir}")
            return cached

    print(f"[01_fetch] Downloading {domain} authentic subset into {raw_dir}...")
    df = pd.read_parquet(parquet_url)
    entries: List[Dict[str, Any]] = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"Extracting {domain} authentic"):
        if row.get("has_mask") or row.get("mask") is not None:
            continue
        sample_id = str(row["sample_id"]).replace("\\", "/")
        stem = Path(sample_id).stem
        out_path = raw_dir / f"{stem}.png"
        with Image.open(io.BytesIO(row["image"]["bytes"])) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            rgb.save(out_path, format="PNG")
        if domain == "columbia_au":
            parts = stem.split("_")
            cam = parts[0] if parts else "unknown"
            scene = "_".join(parts[:2]) if len(parts) >= 2 else stem
            src_id, grp_id, is_ood = f"columbia_{stem}", f"columbia_{scene}", cam in ood_cameras
        else:
            cam, src_id, grp_id, is_ood = "coverage_cam", f"coverage_{stem}", f"coverage_{stem}", False
        entries.append(
            {
                "source_id": src_id,
                "source_group_id": grp_id,
                "domain": domain,
                "camera_model": cam,
                "ood_candidate": is_ood,
                "image_path": out_path.resolve().as_posix(),
                "annotation_path": None,
                "width": int(w),
                "height": int(h),
                "has_polygon_ann": False,
            }
        )
    write_json(meta_path, entries)
    return entries


def index_columbia_authentic(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    col_json = resolve_read_only_path(cfg["read_only_sources"]["columbia_json"])
    ood_cameras = set(cfg["ood_holdout"]["columbia_ood_cameras"])
    entries: List[Dict[str, Any]] = []
    if col_json.exists():
        records = read_json(col_json)
        for img_path_str, mask_flag in records:
            if mask_flag != "Negative":
                continue
            p = _resolve_existing_dataset_img(img_path_str)
            if p is None:
                continue
            stem = p.stem
            parts = stem.split("_")
            camera_model = parts[0] if parts else "unknown"
            scene_id = "_".join(parts[:2]) if len(parts) >= 2 else stem
            with Image.open(p) as im:
                w, h = im.size
            entries.append(
                {
                    "source_id": f"columbia_{stem}",
                    "source_group_id": f"columbia_{scene_id}",
                    "domain": "columbia_au",
                    "camera_model": camera_model,
                    "ood_candidate": camera_model in ood_cameras,
                    "image_path": p.resolve().as_posix(),
                    "annotation_path": None,
                    "width": int(w),
                    "height": int(h),
                    "has_polygon_ann": False,
                }
            )
    if entries:
        return entries
    return _fetch_authentic_from_parquet(
        "columbia_au", cfg["read_only_sources"]["columbia_parquet"], ood_cameras
    )


def index_coverage_authentic(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    cov_json = resolve_read_only_path(cfg["read_only_sources"]["coverage_json"])
    entries: List[Dict[str, Any]] = []
    if cov_json.exists():
        records = read_json(cov_json)
        for img_path_str, mask_flag in records:
            if mask_flag != "Negative":
                continue
            p = _resolve_existing_dataset_img(img_path_str)
            if p is None:
                continue
            stem = p.stem
            with Image.open(p) as im:
                w, h = im.size
            entries.append(
                {
                    "source_id": f"coverage_{stem}",
                    "source_group_id": f"coverage_{stem}",
                    "domain": "coverage_au",
                    "camera_model": "coverage_cam",
                    "ood_candidate": False,
                    "image_path": p.resolve().as_posix(),
                    "annotation_path": None,
                    "width": int(w),
                    "height": int(h),
                    "has_polygon_ann": False,
                }
            )
    if entries:
        return entries
    return _fetch_authentic_from_parquet(
        "coverage_au", cfg["read_only_sources"]["coverage_parquet"], set()
    )


def _valid_coco_polygons(objects_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
    segs = objects_dict.get("segmentation", [])
    bboxes = objects_dict.get("bbox", [])
    cats = objects_dict.get("categories", [])
    valid = []
    for idx in range(min(len(segs), len(bboxes), len(cats))):
        poly_list = segs[idx]
        if not isinstance(poly_list, list) or len(poly_list) == 0:
            continue
        cleaned_polys = [
            p for p in poly_list if isinstance(p, list) and len(p) >= 6 and len(p) % 2 == 0
        ]
        if not cleaned_polys:
            continue
        valid.append(
            {
                "category_id": int(cats[idx]),
                "bbox": [float(v) for v in bboxes[idx]],
                "segmentation": cleaned_polys,
            }
        )
    return valid


def fetch_coco_subset(
    cfg: Dict[str, Any], target_count: int, force: bool = False
) -> List[Dict[str, Any]]:
    coco_cfg = cfg["coco_fetch"]
    coco_dir = resolve_mmid_path(cfg["paths"]["sources_raw_dir"]) / "coco_2017"
    img_dir = coco_dir / "images"
    ann_dir = coco_dir / "annotations"
    img_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    # Check already cached valid files first
    cached_anns = sorted(ann_dir.glob("coco_*.json"))
    cached_entries: List[Dict[str, Any]] = []
    if not force and len(cached_anns) >= target_count:
        for ann_file in cached_anns[:target_count]:
            ann = read_json(ann_file)
            img_path = img_dir / f"{ann['source_id']}.jpg"
            if img_path.exists():
                cached_entries.append(
                    {
                        "source_id": ann["source_id"],
                        "source_group_id": ann["source_id"],
                        "domain": "coco_2017",
                        "camera_model": "coco_wild",
                        "ood_candidate": False,
                        "image_path": img_path.resolve().as_posix(),
                        "annotation_path": ann_file.resolve().as_posix(),
                        "width": int(ann["width"]),
                        "height": int(ann["height"]),
                        "has_polygon_ann": True,
                    }
                )
        if len(cached_entries) >= target_count:
            print(f"[01_fetch] Reusing {len(cached_entries)} cached COCO images from {coco_dir}")
            return cached_entries[:target_count]

    entries_by_id: Dict[str, Dict[str, Any]] = {}
    for ann_file in cached_anns:
        ann = read_json(ann_file)
        img_path = img_dir / f"{ann['source_id']}.jpg"
        if img_path.exists():
            entries_by_id[ann["source_id"]] = {
                "source_id": ann["source_id"],
                "source_group_id": ann["source_id"],
                "domain": "coco_2017",
                "camera_model": "coco_wild",
                "ood_candidate": False,
                "image_path": img_path.resolve().as_posix(),
                "annotation_path": ann_file.resolve().as_posix(),
                "width": int(ann["width"]),
                "height": int(ann["height"]),
                "has_polygon_ann": True,
            }

    batch_size = int(coco_cfg["rows_batch_size"])
    max_scan = int(coco_cfg["max_scan_rows"])
    min_dim = int(coco_cfg["min_image_dim"])
    min_polys = int(coco_cfg["min_valid_polygons"])
    dataset_name = coco_cfg["dataset_name"]
    ds_config = coco_cfg["config"]
    splits_to_scan = [coco_cfg["split"]]
    if coco_cfg.get("fallback_split") and coco_cfg["fallback_split"] not in splits_to_scan:
        splits_to_scan.append(coco_cfg["fallback_split"])

    session = requests.Session()
    pbar = tqdm(total=target_count, initial=len(entries_by_id), desc="Fetching COCO 2017")
    for cur_split in splits_to_scan:
        if len(entries_by_id) >= target_count:
            break
        prefix = "coco_val" if cur_split == "validation" else f"coco_{cur_split[:3]}"
        offset = 0
        while len(entries_by_id) < target_count and offset < max_scan:
            url = (
                f"https://datasets-server.huggingface.co/rows"
                f"?dataset={dataset_name}&config={ds_config}&split={cur_split}"
                f"&offset={offset}&length={batch_size}"
            )
            resp = session.get(url, timeout=30)
            resp.raise_for_status()
            rows = resp.json().get("rows", [])
            if not rows:
                break

            for item in rows:
                if len(entries_by_id) >= target_count:
                    break
                row_idx = int(item["row_idx"])
                source_id = f"{prefix}_{row_idx:05d}"
                if source_id in entries_by_id and not force:
                    continue

                row = item["row"]
                img_info = row["image"]
                w = int(img_info["width"])
                h = int(img_info["height"])
                if min(w, h) < min_dim:
                    continue

                valid_objs = _valid_coco_polygons(row["objects"])
                if len(valid_objs) < min_polys:
                    continue

                img_resp = session.get(img_info["src"], timeout=30)
                if img_resp.status_code != 200:
                    continue
                with Image.open(io.BytesIO(img_resp.content)) as pil_im:
                    if pil_im.mode != "RGB":
                        if pil_im.mode in ("L", "1"):
                            continue
                        pil_im = pil_im.convert("RGB")
                    actual_w, actual_h = pil_im.size
                    img_path = img_dir / f"{source_id}.jpg"
                    pil_im.save(img_path, format="JPEG", quality=96)

                ann_path = ann_dir / f"{source_id}.json"
                ann_payload = {
                    "source_id": source_id,
                    "row_idx": row_idx,
                    "width": actual_w,
                    "height": actual_h,
                    "objects": valid_objs,
                }
                write_json(ann_path, ann_payload)

                entries_by_id[source_id] = {
                    "source_id": source_id,
                    "source_group_id": source_id,
                    "domain": "coco_2017",
                    "camera_model": "coco_wild",
                    "ood_candidate": False,
                    "image_path": img_path.resolve().as_posix(),
                    "annotation_path": ann_path.resolve().as_posix(),
                    "width": int(actual_w),
                    "height": int(actual_h),
                    "has_polygon_ann": True,
                }
                pbar.update(1)

            offset += batch_size
            time.sleep(0.1)

    pbar.close()
    result = sorted(entries_by_id.values(), key=lambda x: x["source_id"])
    return result[:target_count]


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 01: Fetch and index authentic sources.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--profile", type=str, default="pilot", choices=["pilot", "production"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    prof = cfg["profiles"][args.profile]
    coco_target = int(prof["coco_fetch_count"])

    print(f"=== Stage 01: Fetch & Index Multi-Domain Sources (profile={args.profile}) ===")
    col_entries = index_columbia_authentic(cfg)
    cov_entries = index_coverage_authentic(cfg)
    coco_entries = fetch_coco_subset(cfg, target_count=coco_target, force=args.force)

    all_sources = coco_entries + col_entries + cov_entries
    summary = {
        "profile": args.profile,
        "counts_by_domain": {
            "coco_2017": len(coco_entries),
            "columbia_au": len(col_entries),
            "coverage_au": len(cov_entries),
        },
        "total_sources": len(all_sources),
    }

    out_path = resolve_mmid_path(cfg["paths"]["sources_index_path"])
    write_json(out_path, {"summary": summary, "sources": all_sources})
    print(f"[01_fetch] Saved {len(all_sources)} indexed sources -> {out_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
