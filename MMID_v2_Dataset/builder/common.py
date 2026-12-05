"""Shared configuration, I/O, mask geometry, and CIELAB utilities for MMID-v2."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from PIL import Image
from skimage.color import deltaE_cie76, rgb2lab

BUILDER_DIR = Path(__file__).resolve().parent
MMID_ROOT = BUILDER_DIR.parent
WORKSPACE_ROOT = MMID_ROOT.parent


def load_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load builder config.yaml."""
    path = Path(config_path) if config_path else (BUILDER_DIR / "config.yaml")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_mmid_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to MMID_v2_Dataset/ and enforce strict boundary."""
    p = Path(rel_or_abs)
    resolved = p.resolve() if p.is_absolute() else (MMID_ROOT / p).resolve()
    try:
        resolved.relative_to(MMID_ROOT.resolve())
    except ValueError as exc:
        raise ValueError(
            f"Strict boundary violation: write/target path {resolved} escapes {MMID_ROOT}"
        ) from exc
    return resolved


def resolve_read_only_path(rel_or_abs: str | Path) -> Path:
    """Resolve a read-only external source path relative to MMID_v2_Dataset/."""
    p = Path(rel_or_abs)
    return p.resolve() if p.is_absolute() else (MMID_ROOT / p).resolve()


def to_workspace_rel(path: str | Path) -> str:
    """Return forward-slash path relative to workspace root."""
    p = Path(path).resolve()
    try:
        return p.relative_to(WORKSPACE_ROOT.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def to_abs_posix(path: str | Path) -> str:
    """Return absolute forward-slash path for IMDL-BenCo JsonDataset compatibility."""
    p = Path(path)
    if not p.is_absolute():
        p = (WORKSPACE_ROOT / p).resolve()
    else:
        p = p.resolve()
    return p.as_posix()


def ensure_parent(path: str | Path) -> Path:
    p = resolve_mmid_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def read_rgb(path: str | Path) -> np.ndarray:
    """Read an image strictly as HxWx3 uint8 RGB."""
    with Image.open(path) as img:
        return np.array(img.convert("RGB"), dtype=np.uint8)


def read_mask(path: str | Path) -> np.ndarray:
    """Read a binary mask strictly as HxW uint8 with values in {0, 255}."""
    with Image.open(path) as img:
        arr = np.array(img.convert("L"), dtype=np.uint8)
    return np.where(arr >= 128, np.uint8(255), np.uint8(0))


def write_png_rgb(path: str | Path, arr: np.ndarray) -> Path:
    """Write HxWx3 uint8 RGB array losslessly inside MMID_v2_Dataset/."""
    out = ensure_parent(path)
    Image.fromarray(np.asarray(arr, dtype=np.uint8), mode="RGB").save(out, format="PNG")
    return out


DEFAULT_MULTICLASS_PALETTE: Dict[int, List[int]] = {
    0: [0, 0, 0],
    1: [255, 65, 65],
    2: [60, 225, 95],
    3: [60, 160, 255],
    4: [255, 210, 40],
}


def read_label_mask(path: str | Path) -> np.ndarray:
    """Read raw integer class IDs from a grayscale ('L') or paletted ('P') PNG without remapping."""
    with Image.open(path) as img:
        return np.array(img, dtype=np.uint8)


def write_png_mask(path: str | Path, mask: np.ndarray) -> Path:
    """Write HxW uint8 single-channel mask losslessly inside MMID_v2_Dataset/."""
    out = ensure_parent(path)
    arr = np.asarray(mask, dtype=np.uint8)
    Image.fromarray(arr, mode="L").save(out, format="PNG")
    return out


def write_png_paletted_mask(
    path: str | Path,
    label_mask: np.ndarray,
    cfg: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write an 8-bit indexed PNG ('P') keeping exact class IDs (0..4) + vivid viewer colors."""
    out = ensure_parent(path)
    arr = np.asarray(label_mask, dtype=np.uint8)
    pal_cfg = (cfg or {}).get("multiclass_palette", DEFAULT_MULTICLASS_PALETTE)
    palette = [0] * (256 * 3)
    for k_raw, rgb in pal_cfg.items():
        idx = int(k_raw)
        if 0 <= idx < 256 and len(rgb) == 3:
            palette[idx * 3 : idx * 3 + 3] = [int(rgb[0]), int(rgb[1]), int(rgb[2])]
    im = Image.fromarray(arr, mode="P")
    im.putpalette(palette)
    im.save(out, format="PNG")
    return out


def write_json(path: str | Path, payload: Any) -> Path:
    """Write JSON strictly inside MMID_v2_Dataset/."""
    out = ensure_parent(path)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return out


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def tight_bbox(mask_bool: np.ndarray) -> Optional[List[int]]:
    """Return [x, y, w, h] tight bounding box of True pixels, or None if empty."""
    ys, xs = np.where(mask_bool)
    if len(xs) == 0:
        return None
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return [x0, y0, int(x1 - x0 + 1), int(y1 - y0 + 1)]


def classify_scale_tier(
    area_ratio: float,
    bbox: Optional[List[int]],
    cfg: Dict[str, Any],
) -> Optional[str]:
    """Classify edit step into micro/small/medium/large or return None if below floor."""
    if bbox is None:
        return None
    _, _, w, h = bbox
    tiers_cfg = cfg["scale_tiers"]
    if min(w, h) < int(tiers_cfg["min_dim_px"]):
        return None
    if area_ratio < float(tiers_cfg["min_area_ratio"]):
        return None
    if area_ratio > float(tiers_cfg["max_area_ratio"]):
        return None
    for name, (low, high) in tiers_cfg["bounds"].items():
        if low <= area_ratio < high or (name == "large" and area_ratio >= low):
            return name
    return None


def mask_metrics(mask_u8: np.ndarray, cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Compute area_px, area_ratio, bbox [x,y,w,h], and scale_tier."""
    h, w = mask_u8.shape[:2]
    mask_bool = mask_u8 > 127
    area_px = int(mask_bool.sum())
    if area_px == 0:
        return None
    bbox = tight_bbox(mask_bool)
    area_ratio = float(area_px) / float(h * w)
    tier = classify_scale_tier(area_ratio, bbox, cfg)
    if tier is None:
        return None
    return {
        "area_px": area_px,
        "area_ratio": round(area_ratio, 6),
        "bbox": bbox,
        "scale_tier": tier,
    }


def bbox_iou(b1: List[int], b2: List[int]) -> float:
    """Compute IoU between two [x, y, w, h] boxes."""
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix0 = max(x1, x2)
    iy0 = max(y1, y2)
    ix1 = min(x1 + w1, x2 + w2)
    iy1 = min(y1 + h1, y2 + h2)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = float((ix1 - ix0) * (iy1 - iy0))
    union = float(w1 * h1 + w2 * h2) - inter
    return inter / max(1.0, union)


def compute_delta_e_ab(img_before_rgb: np.ndarray, img_after_rgb: np.ndarray) -> np.ndarray:
    """Compute pixel-wise CIELAB Delta-E*ab (CIE76) between two RGB uint8 images."""
    lab_before = rgb2lab(img_before_rgb)
    lab_after = rgb2lab(img_after_rgb)
    return deltaE_cie76(lab_before, lab_after).astype(np.float32)


def keep_largest_valid_components(mask_u8: np.ndarray, min_component_px: int = 36) -> np.ndarray:
    """Drop tiny disconnected rasterization specks while keeping significant components."""
    bin_img = (mask_u8 > 127).astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_img, connectivity=8)
    if n_labels <= 1:
        return (bin_img * 255).astype(np.uint8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max()) if len(areas) else 0
    thresh = max(min_component_px, int(0.10 * max_area))
    out = np.zeros_like(bin_img)
    for lbl in range(1, n_labels):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= thresh:
            out[labels == lbl] = 255
    return out


def extract_boundary_edge(
    mask_u8: np.ndarray,
    scale_tier: Optional[str] = None,
    cfg: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Extract thin scale-aware morphological boundary edges (dilate(M) - erode(M)).

    Returns an all-zero uint8 mask if input mask_u8 is empty.
    """
    bin_m = np.where(mask_u8 > 127, np.uint8(255), np.uint8(0))
    if not (bin_m > 0).any():
        return np.zeros_like(bin_m, dtype=np.uint8)

    tier = scale_tier or "medium"
    k_cfg = (cfg or {}).get("edges", {}).get("scale_kernels", {})
    k_size = int(k_cfg.get(tier, 3 if tier != "large" else 5))

    if tier == "micro":
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (k_size, k_size))
    elif tier == "large":
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (k_size, k_size))
    elif tier == "small":
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    else:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size))

    dilated = cv2.dilate(bin_m, kernel, iterations=1)
    eroded = cv2.erode(bin_m, kernel, iterations=1)
    edge = cv2.subtract(dilated, eroded)

    # Fallback if an ultra-thin sliver collapsed under erosion so interior & edge stay distinct
    if not (eroded > 0).any():
        inner_k = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        edge = cv2.subtract(cv2.dilate(bin_m, inner_k, iterations=1), bin_m)
        if not (edge > 0).any():
            edge = bin_m.copy()

    return np.where(edge > 127, np.uint8(255), np.uint8(0))

