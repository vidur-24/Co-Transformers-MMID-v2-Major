"""Stage 02: Extract object masks from COCO polygons, Colab SAM cache, or CPU SLIC+LAB fallback."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from skimage.color import rgb2lab
from skimage.segmentation import slic
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    keep_largest_valid_components,
    load_config,
    mask_metrics,
    read_json,
    read_mask,
    read_rgb,
    resolve_mmid_path,
    write_json,
    write_png_mask,
)


def _select_round_robin_by_group(
    sources: List[Dict[str, Any]], max_count: int
) -> List[Dict[str, Any]]:
    """Select up to max_count sources evenly across source_group_id buckets."""
    if len(sources) <= max_count:
        return sources
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for src in sources:
        groups[src["source_group_id"]].append(src)
    ordered_keys = sorted(groups.keys())
    selected: List[Dict[str, Any]] = []
    idx = 0
    while len(selected) < max_count:
        progressed = False
        for k in ordered_keys:
            bucket = groups[k]
            if idx < len(bucket):
                selected.append(bucket[idx])
                progressed = True
                if len(selected) >= max_count:
                    break
        if not progressed:
            break
        idx += 1
    return selected


def _object_visual_stats(img_rgb: np.ndarray, mask_u8: np.ndarray) -> Dict[str, float]:
    m = mask_u8 > 127
    if not m.any():
        return {"mean_saturation": 0.0, "rgb_std": 0.0}
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    mean_sat = float(hsv[..., 1][m].mean())
    rgb_std = float(img_rgb[m].std())
    return {"mean_saturation": round(mean_sat, 2), "rgb_std": round(rgb_std, 2)}


def _extract_coco_objects(
    src: Dict[str, Any], img_rgb: np.ndarray, cfg: Dict[str, Any], out_dir: Path
) -> List[Dict[str, Any]]:
    ann = read_json(src["annotation_path"])
    h, w = img_rgb.shape[:2]
    results: List[Dict[str, Any]] = []
    seen_bboxes: List[List[int]] = []

    for obj_idx, obj in enumerate(ann.get("objects", [])):
        mask = np.zeros((h, w), dtype=np.uint8)
        for poly in obj["segmentation"]:
            pts = np.round(np.array(poly, dtype=np.float32).reshape(-1, 2)).astype(np.int32)
            if len(pts) >= 3:
                cv2.fillPoly(mask, [pts], 255)
        mask = keep_largest_valid_components(mask, min_component_px=36)
        metrics = mask_metrics(mask, cfg)
        if metrics is None:
            continue

        # Deduplicate near-identical overlapping polygons inside same image
        duplicate = False
        bx, by, bw, bh = metrics["bbox"]
        for sx, sy, sw, sh in seen_bboxes:
            ix0, iy0 = max(bx, sx), max(by, sy)
            ix1, iy1 = min(bx + bw, sx + sw), min(by + bh, sy + sh)
            if ix1 > ix0 and iy1 > iy0:
                inter = (ix1 - ix0) * (iy1 - iy0)
                union = bw * bh + sw * sh - inter
                if inter / max(1.0, union) > 0.90:
                    duplicate = True
                    break
        if duplicate:
            continue
        seen_bboxes.append(metrics["bbox"])

        vis = _object_visual_stats(img_rgb, mask)
        obj_id = f"{src['source_id']}_obj{obj_idx:03d}"
        mask_path = out_dir / f"{obj_id}.png"
        write_png_mask(mask_path, mask)
        results.append(
            {
                "object_id": obj_id,
                "source_id": src["source_id"],
                "source_group_id": src["source_group_id"],
                "domain": src["domain"],
                "camera_model": src["camera_model"],
                "ood_candidate": bool(src["ood_candidate"]),
                "category_id": int(obj.get("category_id", -1)),
                "mask_path": mask_path.resolve().as_posix(),
                "extractor": "coco_polygon",
                **metrics,
                **vis,
            }
        )
    return results


def _extract_sam_cached_objects(
    src: Dict[str, Any], img_rgb: np.ndarray, cfg: Dict[str, Any], out_dir: Path
) -> List[Dict[str, Any]]:
    sam_dir = resolve_mmid_path(cfg["paths"]["sam_masks_dir"]) / src["source_id"]
    if not sam_dir.exists():
        return []
    sam_files = sorted(sam_dir.glob("*.png"))
    if not sam_files:
        return []

    h, w = img_rgb.shape[:2]
    results: List[Dict[str, Any]] = []
    for idx, sf in enumerate(sam_files):
        mask = read_mask(sf)
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        mask = keep_largest_valid_components(mask, min_component_px=48)
        metrics = mask_metrics(mask, cfg)
        if metrics is None:
            continue
        vis = _object_visual_stats(img_rgb, mask)
        obj_id = f"{src['source_id']}_sam{idx:03d}"
        mask_path = out_dir / f"{obj_id}.png"
        write_png_mask(mask_path, mask)
        results.append(
            {
                "object_id": obj_id,
                "source_id": src["source_id"],
                "source_group_id": src["source_group_id"],
                "domain": src["domain"],
                "camera_model": src["camera_model"],
                "ood_candidate": bool(src["ood_candidate"]),
                "category_id": -1,
                "mask_path": mask_path.resolve().as_posix(),
                "extractor": "sam_cached",
                **metrics,
                **vis,
            }
        )
    return results


def _merge_adjacent_superpixels(labels: np.ndarray, lab_img: np.ndarray, max_de: float = 12.0) -> np.ndarray:
    """Fast union-find merge of adjacent superpixels with close mean CIELAB color."""
    max_lbl = int(labels.max()) + 1
    sums = np.zeros((max_lbl, 3), dtype=np.float64)
    counts = np.zeros(max_lbl, dtype=np.int64)
    for c in range(3):
        sums[:, c] = np.bincount(labels.ravel(), weights=lab_img[..., c].ravel(), minlength=max_lbl)
    counts = np.bincount(labels.ravel(), minlength=max_lbl)
    means = sums / np.maximum(counts[:, None], 1)

    # Adjacency from right and down pixel neighbors
    pairs_h = np.stack([labels[:, :-1].ravel(), labels[:, 1:].ravel()], axis=1)
    pairs_v = np.stack([labels[:-1, :].ravel(), labels[1:, :].ravel()], axis=1)
    pairs = np.vstack([pairs_h[pairs_h[:, 0] != pairs_h[:, 1]], pairs_v[pairs_v[:, 0] != pairs_v[:, 1]]])
    if len(pairs) == 0:
        return labels
    pairs = np.unique(np.sort(pairs, axis=1), axis=0)

    parent = list(range(max_lbl))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        de = float(np.linalg.norm(means[a] - means[b]))
        if de < max_de:
            ra, rb = find(int(a)), find(int(b))
            if ra != rb:
                parent[rb] = ra

    lut = np.array([find(i) for i in range(max_lbl)], dtype=np.int32)
    return lut[labels]


def _extract_slic_lab_objects(
    src: Dict[str, Any], img_rgb: np.ndarray, cfg: Dict[str, Any], out_dir: Path
) -> List[Dict[str, Any]]:
    """Lightweight CPU region proposal extractor for unannotated domains (Columbia/COVERAGE)."""
    h, w = img_rgb.shape[:2]
    work_dim = 256
    small_rgb = cv2.resize(img_rgb, (work_dim, work_dim), interpolation=cv2.INTER_AREA)
    small_lab = rgb2lab(small_rgb)

    cand_maps: List[np.ndarray] = []
    # Fine SLIC yields micro/small object parts; medium & merged coarse yield medium/large regions
    lbl_fine = slic(small_rgb, n_segments=140, compactness=12.0, start_label=0, channel_axis=-1)
    cand_maps.append(lbl_fine)
    lbl_med = slic(small_rgb, n_segments=45, compactness=14.0, start_label=0, channel_axis=-1)
    cand_maps.append(lbl_med)
    lbl_coarse = slic(small_rgb, n_segments=28, compactness=15.0, start_label=0, channel_axis=-1)
    cand_maps.append(_merge_adjacent_superpixels(lbl_coarse, small_lab, max_de=11.0))

    candidates_by_tier: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    for lmap in cand_maps:
        unique_lbls = np.unique(lmap)
        for lbl in unique_lbls:
            sub = (lmap == lbl).astype(np.uint8) * 255
            area_small = int((sub > 0).sum())
            if area_small < 18:
                continue
            # Keep compact non-degenerate interior/object-like regions
            ys, xs = np.where(sub > 0)
            cx, cy = float(xs.mean()) / work_dim, float(ys.mean()) / work_dim
            if not (0.06 <= cx <= 0.94 and 0.06 <= cy <= 0.94):
                continue
            if float(small_rgb[sub > 0].std()) < 8.0:
                continue

            full_mask = cv2.resize(sub, (w, h), interpolation=cv2.INTER_LINEAR)
            full_mask = np.where(full_mask >= 128, np.uint8(255), np.uint8(0))
            full_mask = cv2.morphologyEx(full_mask, cv2.MORPH_CLOSE, kernel)
            full_mask = keep_largest_valid_components(full_mask, min_component_px=48)

            metrics = mask_metrics(full_mask, cfg)
            if metrics is None:
                continue
            vis = _object_visual_stats(img_rgb, full_mask)
            # Score balances texture richness and color saturation
            score = vis["rgb_std"] + 0.35 * vis["mean_saturation"]
            candidates_by_tier[metrics["scale_tier"]].append(
                {
                    "mask": full_mask,
                    "metrics": metrics,
                    "vis": vis,
                    "score": score,
                }
            )

    # Select diverse non-overlapping objects across all 4 tiers (up to 8 per image)
    chosen: List[Dict[str, Any]] = []
    chosen_masks: List[np.ndarray] = []
    tier_quotas = [("micro", 2), ("small", 2), ("medium", 2), ("large", 2)]

    for tier_name, quota in tier_quotas:
        pool = sorted(candidates_by_tier.get(tier_name, []), key=lambda x: -x["score"])
        added = 0
        for cand in pool:
            if added >= quota:
                break
            m_bool = cand["mask"] > 127
            overlaps_existing = any(
                (m_bool & (pm > 127)).sum() / max(1, min(m_bool.sum(), (pm > 127).sum())) > 0.35
                for pm in chosen_masks
            )
            if overlaps_existing:
                continue
            chosen.append(cand)
            chosen_masks.append(cand["mask"])
            added += 1

    results: List[Dict[str, Any]] = []
    for idx, cand in enumerate(chosen):
        obj_id = f"{src['source_id']}_reg{idx:03d}"
        mask_path = out_dir / f"{obj_id}.png"
        write_png_mask(mask_path, cand["mask"])
        results.append(
            {
                "object_id": obj_id,
                "source_id": src["source_id"],
                "source_group_id": src["source_group_id"],
                "domain": src["domain"],
                "camera_model": src["camera_model"],
                "ood_candidate": bool(src["ood_candidate"]),
                "category_id": -1,
                "mask_path": mask_path.resolve().as_posix(),
                "extractor": "slic_lab_cpu",
                **cand["metrics"],
                **cand["vis"],
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 02: Extract object masks.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--profile", type=str, default="pilot", choices=["pilot", "production"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    prof = cfg["profiles"][args.profile]
    max_per_domain = int(prof["max_sources_per_domain_objects"])

    sources_payload = read_json(resolve_mmid_path(cfg["paths"]["sources_index_path"]))
    sources_by_domain: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for src in sources_payload["sources"]:
        sources_by_domain[src["domain"]].append(src)

    selected_sources: List[Dict[str, Any]] = []
    for dom in cfg["domains"]:
        dom_pool = sources_by_domain.get(dom, [])
        selected_sources.extend(_select_round_robin_by_group(dom_pool, max_per_domain))

    obj_cache_root = resolve_mmid_path(cfg["paths"]["objects_cache_dir"])
    all_objects: List[Dict[str, Any]] = []
    tier_counts: Dict[str, int] = defaultdict(int)
    domain_obj_counts: Dict[str, int] = defaultdict(int)

    print(f"=== Stage 02: Extract Object Masks ({len(selected_sources)} sources) ===")
    for src in tqdm(selected_sources, desc="Extracting object masks"):
        dom_dir = obj_cache_root / src["domain"]
        dom_dir.mkdir(parents=True, exist_ok=True)
        img_rgb = read_rgb(src["image_path"])

        if src.get("has_polygon_ann") and src.get("annotation_path"):
            objs = _extract_coco_objects(src, img_rgb, cfg, dom_dir)
        else:
            objs = _extract_sam_cached_objects(src, img_rgb, cfg, dom_dir)
            if not objs:
                objs = _extract_slic_lab_objects(src, img_rgb, cfg, dom_dir)

        for obj in objs:
            tier_counts[obj["scale_tier"]] += 1
            domain_obj_counts[obj["domain"]] += 1
        all_objects.extend(objs)

    summary = {
        "profile": args.profile,
        "selected_sources_count": len(selected_sources),
        "total_objects": len(all_objects),
        "objects_by_domain": dict(domain_obj_counts),
        "objects_by_tier": dict(tier_counts),
    }
    out_path = resolve_mmid_path(cfg["paths"]["objects_index_path"])
    write_json(out_path, {"summary": summary, "objects": all_objects, "sources_used": selected_sources})
    print(f"[02_extract] Saved {len(all_objects)} object masks -> {out_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
