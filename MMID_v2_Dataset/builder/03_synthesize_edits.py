"""Stage 03: Sequential multi-step manipulation synthesizer with controlled overlap and scale tiers."""

from __future__ import annotations

import argparse
import gc
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    bbox_iou,
    compute_delta_e_ab,
    keep_largest_valid_components,
    load_config,
    mask_metrics,
    read_json,
    read_mask,
    read_rgb,
    resolve_mmid_path,
    tight_bbox,
    write_json,
    write_png_mask,
    write_png_rgb,
)


def _resize_patch_and_mask(
    patch_rgb: np.ndarray,
    patch_mask: np.ndarray,
    target_tier: str,
    canvas_shape: Tuple[int, int],
    cfg: Dict[str, Any],
    rng: random.Random,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Resize a tight donor patch & mask to hit target_tier inside canvas_shape."""
    ch, cw = canvas_shape
    canvas_area = float(ch * cw)
    low_r, high_r = cfg["scale_tiers"]["bounds"][target_tier]
    # Stay safely inside tier bounds
    safe_low = low_r * 1.15
    safe_high = high_r * 0.85
    if safe_low >= safe_high:
        safe_low, safe_high = low_r, high_r
    target_ratio = rng.uniform(safe_low, safe_high)
    target_area = target_ratio * canvas_area

    cur_area = float((patch_mask > 127).sum())
    if cur_area <= 0:
        return None
    scale = float(np.sqrt(target_area / cur_area))

    ph, pw = patch_rgb.shape[:2]
    new_w = int(round(pw * scale))
    new_h = int(round(ph * scale))
    min_dim = int(cfg["scale_tiers"]["min_dim_px"]) + 2

    # Ensure minimum pixel floor and ensure patch fits inside canvas with margin
    max_w = int(cw * 0.68)
    max_h = int(ch * 0.68)
    if min(new_w, new_h) < min_dim:
        boost = float(min_dim) / max(1.0, float(min(new_w, new_h)))
        new_w = int(np.ceil(new_w * boost))
        new_h = int(np.ceil(new_h * boost))
    if new_w > max_w or new_h > max_h:
        shrink = min(max_w / max(1.0, float(new_w)), max_h / max(1.0, float(new_h)))
        new_w = int(np.floor(new_w * shrink))
        new_h = int(np.floor(new_h * shrink))
    if min(new_w, new_h) < min_dim:
        return None

    res_rgb = cv2.resize(patch_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    res_mask = cv2.resize(patch_mask, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    res_mask = np.where(res_mask >= 128, np.uint8(255), np.uint8(0))

    # Optional random flip
    if rng.random() < 0.5:
        res_rgb = np.fliplr(res_rgb).copy()
        res_mask = np.fliplr(res_mask).copy()

    if int((res_mask > 127).sum()) < int(cfg["scale_tiers"]["min_dim_px"]) ** 2 * 0.4:
        return None
    return res_rgb, res_mask


def _find_placement(
    patch_h: int,
    patch_w: int,
    canvas_h: int,
    canvas_w: int,
    patch_mask: np.ndarray,
    occupied_bboxes: List[List[int]],
    occupied_union: np.ndarray,
    overlap_target_mask: Optional[np.ndarray],
    rng: random.Random,
) -> Optional[Tuple[int, int]]:
    """Find (x0, y0) top-left placement for patch satisfying disjoint or overlap constraint."""
    margin = 4
    max_x0 = canvas_w - patch_w - margin
    max_y0 = canvas_h - patch_h - margin
    if max_x0 < margin or max_y0 < margin:
        return None

    patch_bool = patch_mask > 127
    patch_area = int(patch_bool.sum())
    if patch_area == 0:
        return None

    if overlap_target_mask is not None:
        tb = tight_bbox(overlap_target_mask > 127)
        if tb is None:
            return None
        tx, ty, tw, th = tb
        tcx, tcy = tx + tw // 2, ty + th // 2
        target_area = int((overlap_target_mask > 127).sum())
        min_inter = max(24, int(0.15 * min(patch_area, target_area)))

        for _ in range(50):
            # Jitter around target center so objects overlap naturally
            jx = rng.randint(-max(8, tw // 2), max(8, tw // 2))
            jy = rng.randint(-max(8, th // 2), max(8, th // 2))
            x0 = int(np.clip(tcx - patch_w // 2 + jx, margin, max_x0))
            y0 = int(np.clip(tcy - patch_h // 2 + jy, margin, max_y0))
            sub_target = overlap_target_mask[y0 : y0 + patch_h, x0 : x0 + patch_w] > 127
            inter = int((patch_bool & sub_target).sum())
            if inter >= min_inter:
                return x0, y0
        # Deterministic center alignment fallback
        x0 = int(np.clip(tcx - patch_w // 2, margin, max_x0))
        y0 = int(np.clip(tcy - patch_h // 2, margin, max_y0))
        sub_target = overlap_target_mask[y0 : y0 + patch_h, x0 : x0 + patch_w] > 127
        if int((patch_bool & sub_target).sum()) > 0:
            return x0, y0
        return None

    # Disjoint placement: zero bbox IoU & zero pixel intersection
    for _ in range(60):
        x0 = rng.randint(margin, max_x0)
        y0 = rng.randint(margin, max_y0)
        cand_bbox = [x0, y0, patch_w, patch_h]
        if any(bbox_iou(cand_bbox, ob) > 0.0 for ob in occupied_bboxes):
            continue
        if (patch_bool & (occupied_union[y0 : y0 + patch_h, x0 : x0 + patch_w] > 127)).any():
            continue
        return x0, y0

    # Grid search fallback
    step_x = max(8, (max_x0 - margin) // 12)
    step_y = max(8, (max_y0 - margin) // 12)
    for y0 in range(margin, max_y0 + 1, step_y):
        for x0 in range(margin, max_x0 + 1, step_x):
            cand_bbox = [x0, y0, patch_w, patch_h]
            if any(bbox_iou(cand_bbox, ob) > 0.0 for ob in occupied_bboxes):
                continue
            if not (patch_bool & (occupied_union[y0 : y0 + patch_h, x0 : x0 + patch_w] > 127)).any():
                return x0, y0
    return None


def _synthesize_free_region_mask(
    canvas_rgb: np.ndarray,
    target_tier: str,
    occupied_bboxes: List[List[int]],
    occupied_union: np.ndarray,
    cfg: Dict[str, Any],
    rng: random.Random,
) -> Optional[np.ndarray]:
    """Generate a clean organic polygon mask in unoccupied textured canvas area."""
    h, w = canvas_rgb.shape[:2]
    low_r, high_r = cfg["scale_tiers"]["bounds"][target_tier]
    target_ratio = rng.uniform(low_r * 1.2, min(high_r * 0.85, 0.25))
    target_area = target_ratio * float(h * w)
    rad = max(8, int(round(np.sqrt(target_area / np.pi))))
    pw = min(int(w * 0.6), max(16, rad * 2 + 4))
    ph = min(int(h * 0.6), max(16, rad * 2 + 4))

    # Build a natural perturbed polygon inside (pw, ph)
    n_pts = rng.randint(9, 14)
    angles = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    cx, cy = pw / 2.0, ph / 2.0
    pts = []
    for ang in angles:
        rx = (pw * 0.42) * rng.uniform(0.75, 1.0)
        ry = (ph * 0.42) * rng.uniform(0.75, 1.0)
        pts.append([int(round(cx + rx * np.cos(ang))), int(round(cy + ry * np.sin(ang)))])
    local_mask = np.zeros((ph, pw), dtype=np.uint8)
    cv2.fillPoly(local_mask, [np.array(pts, dtype=np.int32)], 255)

    for _ in range(50):
        pos = _find_placement(ph, pw, h, w, local_mask, occupied_bboxes, occupied_union, None, rng)
        if pos is None:
            return None
        x0, y0 = pos
        full = np.zeros((h, w), dtype=np.uint8)
        full[y0 : y0 + ph, x0 : x0 + pw] = local_mask
        if float(canvas_rgb[full > 127].std()) >= 6.0 and mask_metrics(full, cfg) is not None:
            return full
    return None


def _apply_splicing(
    canvas: np.ndarray,
    donor_pool: List[Dict[str, Any]],
    donor_img_cache: Dict[str, np.ndarray],
    target_tier: str,
    mechanism: str,
    occupied_bboxes: List[List[int]],
    occupied_union: np.ndarray,
    overlap_target_mask: Optional[np.ndarray],
    cfg: Dict[str, Any],
    rng: random.Random,
) -> Optional[Dict[str, Any]]:
    h, w = canvas.shape[:2]
    # Shuffle candidate donors preferring requested tier or COCO polygons
    candidates = list(donor_pool)
    rng.shuffle(candidates)
    candidates.sort(key=lambda o: (0 if o["extractor"] == "coco_polygon" else 1, 0 if o["scale_tier"] == target_tier else 1))

    for donor in candidates[:35]:
        d_mask_full = read_mask(donor["mask_path"])
        tb = tight_bbox(d_mask_full > 127)
        if tb is None:
            continue
        dx, dy, dw, dh = tb
        if donor["source_id"] not in donor_img_cache:
            # Resolve image path from sources index cache
            donor_img_cache[donor["source_id"]] = read_rgb(donor["image_path"])
        d_img_full = donor_img_cache[donor["source_id"]]

        # Crop with 6px context padding for clean Poisson gradients
        pad = 6
        dh_full, dw_full = d_img_full.shape[:2]
        cx0 = max(0, dx - pad)
        cy0 = max(0, dy - pad)
        cx1 = min(dw_full, dx + dw + pad)
        cy1 = min(dh_full, dy + dh + pad)
        patch_rgb = d_img_full[cy0:cy1, cx0:cx1]
        patch_mask = d_mask_full[cy0:cy1, cx0:cx1]

        resized = _resize_patch_and_mask(patch_rgb, patch_mask, target_tier, (h, w), cfg, rng)
        if resized is None:
            continue
        res_rgb, res_mask = resized
        ph, pw = res_rgb.shape[:2]

        # Clear 1px outer ring of res_mask so Poisson seamlessClone never touches patch border
        res_mask[0, :] = 0
        res_mask[-1, :] = 0
        res_mask[:, 0] = 0
        res_mask[:, -1] = 0
        if mask_metrics(res_mask, cfg) is None:
            continue

        pos = _find_placement(
            ph, pw, h, w, res_mask, occupied_bboxes, occupied_union, overlap_target_mask, rng
        )
        if pos is None:
            continue
        x0, y0 = pos

        step_mask = np.zeros((h, w), dtype=np.uint8)
        step_mask[y0 : y0 + ph, x0 : x0 + pw] = res_mask
        metrics = mask_metrics(step_mask, cfg)
        if metrics is None:
            continue

        out_canvas = canvas.copy()
        actual_mech = mechanism

        if mechanism == "poisson_blend":
            # Ensure mask inside ROI has at least 2px margin inside canvas
            center = (x0 + pw // 2, y0 + ph // 2)
            try:
                bgr_src = cv2.cvtColor(res_rgb, cv2.COLOR_RGB2BGR)
                bgr_dst = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
                blended = cv2.seamlessClone(bgr_src, bgr_dst, res_mask, center, cv2.NORMAL_CLONE)
                out_canvas = cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)
            except cv2.error:
                actual_mech = "alpha_feather"

        if actual_mech == "alpha_feather":
            k = 3 if metrics["scale_tier"] == "micro" else 5
            alpha = cv2.GaussianBlur(res_mask.astype(np.float32) / 255.0, (k, k), 0)[..., None]
            # Mild luminance match toward destination neighborhood
            roi_bg = canvas[y0 : y0 + ph, x0 : x0 + pw].astype(np.float32)
            fg = res_rgb.astype(np.float32)
            m_fg = res_mask > 127
            if m_fg.any():
                shift = np.clip(roi_bg.mean(axis=(0, 1)) - fg[m_fg].mean(axis=0), -18.0, 18.0)
                fg = np.clip(fg + 0.35 * shift, 0.0, 255.0)
            blended_roi = alpha * fg + (1.0 - alpha) * roi_bg
            out_canvas[y0 : y0 + ph, x0 : x0 + pw] = np.clip(blended_roi, 0, 255).astype(np.uint8)
        elif actual_mech == "hard_paste":
            roi_out = out_canvas[y0 : y0 + ph, x0 : x0 + pw]
            m_fg = res_mask > 127
            roi_out[m_fg] = res_rgb[m_fg]

        diff_l1 = float(np.abs(out_canvas.astype(np.float32) - canvas.astype(np.float32))[step_mask > 127].mean())
        if diff_l1 < 2.5:
            continue

        return {
            "canvas": out_canvas,
            "step_mask": step_mask,
            "donor_source_id": donor["source_id"],
            "donor_group_id": donor["source_group_id"],
            "mechanism": actual_mech,
            "blending_mode": actual_mech.replace("_blend", "").replace("_feather", "").replace("_paste", ""),
            "metrics": metrics,
        }
    return None


def _apply_copy_move(
    canvas: np.ndarray,
    base_objects: List[Dict[str, Any]],
    target_tier: str,
    mechanism: str,
    occupied_bboxes: List[List[int]],
    occupied_union: np.ndarray,
    overlap_target_mask: Optional[np.ndarray],
    image_id: str,
    step_idx: int,
    cfg: Dict[str, Any],
    rng: random.Random,
) -> Optional[Dict[str, Any]]:
    h, w = canvas.shape[:2]
    # Build candidate source masks from base objects + synthetic free region if needed
    cand_masks: List[np.ndarray] = []
    sorted_objs = sorted(
        base_objects,
        key=lambda o: (0 if o["scale_tier"] == target_tier else 1, -o["rgb_std"]),
    )
    for obj in sorted_objs:
        m = read_mask(obj["mask_path"])
        if mask_metrics(m, cfg) is not None:
            cand_masks.append(m)
    synth_m = _synthesize_free_region_mask(canvas, target_tier, occupied_bboxes, occupied_union, cfg, rng)
    if synth_m is not None:
        cand_masks.append(synth_m)

    for src_mask_full in cand_masks[:12]:
        src_metrics = mask_metrics(src_mask_full, cfg)
        if src_metrics is None:
            continue
        sx, sy, sw, sh = src_metrics["bbox"]
        # In disjoint mode, source mask itself must not collide with occupied regions
        if overlap_target_mask is None:
            if any(bbox_iou(src_metrics["bbox"], ob) > 0.0 for ob in occupied_bboxes):
                continue
            if ((src_mask_full > 127) & (occupied_union > 127)).any():
                continue

        src_patch = canvas[sy : sy + sh, sx : sx + sw].copy()
        src_local_mask = src_mask_full[sy : sy + sh, sx : sx + sw].copy()

        # Apply copy-move transform according to mechanism
        angle = 0.0
        scale = 1.0
        flipped = False
        tgt_patch = src_patch
        tgt_local_mask = src_local_mask

        if mechanism == "shift_rot":
            angle = rng.choice([-1, 1]) * rng.uniform(6.0, 22.0)
        elif mechanism == "shift_scale":
            scale = rng.uniform(0.82, 1.18)
        elif mechanism == "flip_rot":
            flipped = True
            angle = rng.choice([-1, 1]) * rng.uniform(10.0, 35.0)

        if flipped:
            tgt_patch = np.fliplr(tgt_patch).copy()
            tgt_local_mask = np.fliplr(tgt_local_mask).copy()
        if abs(angle) > 0.5 or abs(scale - 1.0) > 0.02:
            mat = cv2.getRotationMatrix2D((sw / 2.0, sh / 2.0), angle, scale)
            tgt_patch = cv2.warpAffine(tgt_patch, mat, (sw, sh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
            tgt_local_mask = cv2.warpAffine(tgt_local_mask, mat, (sw, sh), flags=cv2.INTER_LINEAR, borderValue=0)
            tgt_local_mask = np.where(tgt_local_mask >= 128, np.uint8(255), np.uint8(0))

        tb_tgt = tight_bbox(tgt_local_mask > 127)
        if tb_tgt is None:
            continue
        tx0, ty0, tw, th = tb_tgt
        tgt_patch = tgt_patch[ty0 : ty0 + th, tx0 : tx0 + tw]
        tgt_local_mask = tgt_local_mask[ty0 : ty0 + th, tx0 : tx0 + tw]

        # Build combined prohibition mask for target so target NEVER intersects source
        src_plus_occ_boxes = occupied_bboxes + [src_metrics["bbox"]]
        src_plus_occ_union = np.maximum(occupied_union, src_mask_full)

        pos = _find_placement(
            th,
            tw,
            h,
            w,
            tgt_local_mask,
            src_plus_occ_boxes if overlap_target_mask is None else [src_metrics["bbox"]],
            src_plus_occ_union if overlap_target_mask is None else src_mask_full,
            overlap_target_mask,
            rng,
        )
        if pos is None:
            continue
        x0, y0 = pos

        tgt_mask_full = np.zeros((h, w), dtype=np.uint8)
        tgt_mask_full[y0 : y0 + th, x0 : x0 + tw] = tgt_local_mask
        if ((src_mask_full > 127) & (tgt_mask_full > 127)).any():
            continue

        tgt_metrics = mask_metrics(tgt_mask_full, cfg)
        if tgt_metrics is None:
            continue

        k = 3 if tgt_metrics["scale_tier"] == "micro" else 5
        alpha = cv2.GaussianBlur(tgt_local_mask.astype(np.float32) / 255.0, (k, k), 0)[..., None]
        out_canvas = canvas.copy()
        roi_bg = out_canvas[y0 : y0 + th, x0 : x0 + tw].astype(np.float32)
        blended_roi = alpha * tgt_patch.astype(np.float32) + (1.0 - alpha) * roi_bg
        out_canvas[y0 : y0 + th, x0 : x0 + tw] = np.clip(blended_roi, 0, 255).astype(np.uint8)

        diff_l1 = float(np.abs(out_canvas.astype(np.float32) - canvas.astype(np.float32))[tgt_mask_full > 127].mean())
        if diff_l1 < 3.0:
            continue

        pair_id = f"{image_id}_cm_s{step_idx}"
        return {
            "canvas": out_canvas,
            "source_mask": src_mask_full,
            "target_mask": tgt_mask_full,
            "source_metrics": src_metrics,
            "target_metrics": tgt_metrics,
            "pair_id": pair_id,
            "mechanism": f"copy_move_{mechanism}",
            "transform": {
                "dx": int(x0 - sx),
                "dy": int(y0 - sy),
                "angle_deg": round(float(angle), 2),
                "scale": round(float(scale), 3),
                "flipped": bool(flipped),
            },
        }
    return None


def _load_ai_inpaint_cache(cfg: Dict[str, Any]) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    """Load Phase 2 Colab AI inpainting index if cached inside MMID_v2_Dataset/cache/ai_inpaint/."""
    ai_cfg = cfg.get("ai_inpaint", {})
    if not ai_cfg.get("use_cached_if_available", True):
        return {}
    idx_rel = ai_cfg.get("index_path", "cache/ai_inpaint/ai_inpaint_index.json")
    idx_path = resolve_mmid_path(idx_rel)
    if not idx_path.exists():
        return {}
    payload = read_json(idx_path)
    lookup: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for entry in payload.get("entries", []):
        key = (entry["source_id"], entry["object_id"], entry["mechanism"])
        lookup[key] = entry
    return lookup


class LiveAIInpainter:
    """Optional GPU inpainter activated via --use-live-ai-inpaint on Colab GPU."""

    LAMA_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled
        self._lama_jit = None
        self._lama_device = None
        self._sd_pipe = None

    def available(self, mechanism: str) -> bool:
        if not self.enabled:
            return False
        if mechanism == "lama":
            if self._lama_jit is None:
                try:
                    import urllib.request
                    import torch

                    models_dir = resolve_mmid_path("cache/models")
                    models_dir.mkdir(parents=True, exist_ok=True)
                    ckpt = models_dir / "big-lama.pt"
                    if not ckpt.exists():
                        urllib.request.urlretrieve(self.LAMA_URL, ckpt)
                    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    self._lama_jit = torch.jit.load(str(ckpt), map_location=dev).eval()
                    self._lama_device = dev
                except Exception:
                    return False
            return True
        if mechanism == "sd_inpaint":
            if self._sd_pipe is None:
                try:
                    import torch
                    from diffusers import StableDiffusionInpaintPipeline

                    hf_cache = (
                        Path("/tmp/mmid_hf_cache")
                        if Path("/content").exists()
                        else resolve_mmid_path("cache/models/hf_cache")
                    )
                    hf_cache.mkdir(parents=True, exist_ok=True)
                    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
                    pipe = StableDiffusionInpaintPipeline.from_pretrained(
                        "stable-diffusion-v1-5/stable-diffusion-inpainting",
                        torch_dtype=dtype,
                        variant="fp16",
                        use_safetensors=True,
                        safety_checker=None,
                        requires_safety_checker=False,
                        cache_dir=str(hf_cache),
                    )
                    if torch.cuda.is_available():
                        pipe = pipe.to("cuda")
                        pipe.enable_attention_slicing()
                    pipe.set_progress_bar_config(disable=True)
                    self._sd_pipe = pipe
                except Exception:
                    return False
            return True
        return False

    def inpaint(self, canvas_rgb: np.ndarray, mask_u8: np.ndarray, mechanism: str, seed: int) -> Optional[np.ndarray]:
        if not self.available(mechanism):
            return None
        from PIL import Image
        h, w = canvas_rgb.shape[:2]
        if mechanism == "lama":
            import torch

            pad_h = (8 - h % 8) % 8
            pad_w = (8 - w % 8) % 8
            img_pad = np.pad(canvas_rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="symmetric")
            msk_pad = np.pad((mask_u8 > 127).astype(np.float32), ((0, pad_h), (0, pad_w)), mode="symmetric")
            img_t = torch.from_numpy(img_pad).permute(2, 0, 1).unsqueeze(0).float().div(255.0).to(self._lama_device)
            msk_t = torch.from_numpy(msk_pad).unsqueeze(0).unsqueeze(0).to(self._lama_device)
            with torch.no_grad():
                out_t = self._lama_jit(img_t, msk_t)
            raw_out = out_t[0].permute(1, 2, 0).detach().cpu().numpy()
            if float(raw_out.max()) <= 1.5:
                raw_out = raw_out * 255.0
            out_arr = np.clip(raw_out, 0, 255).astype(np.uint8)[:h, :w].copy()
            return out_arr
        if mechanism == "sd_inpaint":
            import torch
            pil_img = Image.fromarray(canvas_rgb, mode="RGB")
            pil_mask = Image.fromarray(mask_u8, mode="L")
            gen = torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed)
            res = self._sd_pipe(
                prompt="clean natural empty background continuation, photorealistic, seamless texture, no object",
                negative_prompt="object, person, text, watermark, artifacts, blurry",
                image=pil_img.resize((512, 512)),
                mask_image=pil_mask.resize((512, 512)),
                num_inference_steps=20,
                guidance_scale=7.0,
                generator=gen,
            ).images[0]
            res_full = np.array(res.resize((w, h), Image.BILINEAR).convert("RGB"), dtype=np.uint8)
            alpha = cv2.GaussianBlur(mask_u8.astype(np.float32) / 255.0, (5, 5), 0)[..., None]
            return np.clip(alpha * res_full.astype(np.float32) + (1.0 - alpha) * canvas_rgb.astype(np.float32), 0, 255).astype(np.uint8)
        return None


def _apply_removal(
    canvas: np.ndarray,
    base_objects: List[Dict[str, Any]],
    target_tier: str,
    mechanism: str,
    occupied_bboxes: List[List[int]],
    occupied_union: np.ndarray,
    overlap_target_mask: Optional[np.ndarray],
    cfg: Dict[str, Any],
    rng: random.Random,
    ai_cache: Optional[Dict[Tuple[str, str, str], Dict[str, Any]]] = None,
    live_ai: Optional[LiveAIInpainter] = None,
) -> Optional[Dict[str, Any]]:
    h, w = canvas.shape[:2]
    cand_items: List[Tuple[Optional[Dict[str, Any]], np.ndarray]] = []

    if overlap_target_mask is not None:
        # Partial removal overlapping a prior edited object (e.g. Splice -> Partial Removal)
        tb = tight_bbox(overlap_target_mask > 127)
        if tb is not None:
            tx, ty, tw, th = tb
            sub = np.zeros((h, w), dtype=np.uint8)
            # Erase an interior overlapping half/region so both steps remain represented
            cut_x0 = tx + int(tw * rng.uniform(0.15, 0.45))
            cut_y0 = ty + int(th * rng.uniform(0.10, 0.35))
            cut_x1 = min(w - 2, tx + tw + max(6, int(tw * 0.2)))
            cut_y1 = min(h - 2, ty + th + max(6, int(th * 0.2)))
            if cut_x1 - cut_x0 >= 12 and cut_y1 - cut_y0 >= 12:
                cv2.ellipse(
                    sub,
                    ((cut_x0 + cut_x1) // 2, (cut_y0 + cut_y1) // 2),
                    (max(6, (cut_x1 - cut_x0) // 2), max(6, (cut_y1 - cut_y0) // 2)),
                    rng.uniform(0, 180),
                    0,
                    360,
                    255,
                    -1,
                )
                if ((sub > 127) & (overlap_target_mask > 127)).sum() >= 24:
                    cand_items.append((None, sub))
    else:
        sorted_objs = sorted(
            base_objects,
            key=lambda o: (0 if o["scale_tier"] == target_tier else 1, -o["rgb_std"]),
        )
        for obj in sorted_objs:
            m = read_mask(obj["mask_path"])
            mb = tight_bbox(m > 127)
            if mb is None:
                continue
            if any(bbox_iou(mb, ob) > 0.0 for ob in occupied_bboxes):
                continue
            if ((m > 127) & (occupied_union > 127)).any():
                continue
            cand_items.append((obj, m))
        synth_m = _synthesize_free_region_mask(canvas, target_tier, occupied_bboxes, occupied_union, cfg, rng)
        if synth_m is not None:
            cand_items.append((None, synth_m))

    inpaint_flag = cv2.INPAINT_NS if mechanism == "cv2_ns" else cv2.INPAINT_TELEA
    bgr_canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)

    for obj_meta, raw_m in cand_items[:10]:
        m_metrics_raw = mask_metrics(raw_m, cfg)
        if m_metrics_raw is None:
            continue
        k = 3 if m_metrics_raw["scale_tier"] == "micro" else 5
        dilated = cv2.dilate(raw_m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)), iterations=1)
        metrics = mask_metrics(dilated, cfg)
        if metrics is None:
            continue
        # Ensure dilated mask stays disjoint in non-overlap mode
        if overlap_target_mask is None:
            if any(bbox_iou(metrics["bbox"], ob) > 0.0 for ob in occupied_bboxes):
                continue
            if ((dilated > 127) & (occupied_union > 127)).any():
                continue

        rgb_out: Optional[np.ndarray] = None
        actual_mech = mechanism

        # 1. Try Phase 2 cached AI inpaint pool if disjoint from prior edits and matching object exists
        if (
            ai_cache
            and obj_meta is not None
            and overlap_target_mask is None
            and mechanism in ("lama", "sd_inpaint")
        ):
            cached = ai_cache.get((obj_meta["source_id"], obj_meta["object_id"], mechanism))
            if cached is not None:
                cached_p = resolve_mmid_path(cached["inpainted_path"]) if not Path(cached["inpainted_path"]).is_absolute() else Path(cached["inpainted_path"])
                if not cached_p.exists():
                    cached_p = resolve_mmid_path(f"cache/ai_inpaint/images/{Path(cached['inpainted_path']).name}")
                if cached_p.exists():
                    inpaint_img = read_rgb(cached_p)
                    if inpaint_img.shape[:2] == (h, w):
                        alpha = cv2.GaussianBlur(dilated.astype(np.float32) / 255.0, (k, k), 0)[..., None]
                        rgb_out = np.clip(
                            alpha * inpaint_img.astype(np.float32) + (1.0 - alpha) * canvas.astype(np.float32),
                            0,
                            255,
                        ).astype(np.uint8)

        # 2. Try live Colab GPU AI inpaint if explicitly enabled
        if rgb_out is None and live_ai is not None and mechanism in ("lama", "sd_inpaint"):
            rgb_out = live_ai.inpaint(canvas, dilated, mechanism, rng.randint(0, 2**31 - 1))

        # 3. Classical OpenCV fallback if AI mechanisms not cached/enabled
        if rgb_out is None:
            if actual_mech in ("lama", "sd_inpaint"):
                actual_mech = "cv2_telea"
                inpaint_flag = cv2.INPAINT_TELEA
            radius = 3 if metrics["scale_tier"] == "micro" else 5
            bgr_out = cv2.inpaint(bgr_canvas, dilated, radius, inpaint_flag)
            rgb_out = cv2.cvtColor(bgr_out, cv2.COLOR_BGR2RGB)

        diff_l1 = float(np.abs(rgb_out.astype(np.float32) - canvas.astype(np.float32))[dilated > 127].mean())
        if diff_l1 < 2.5:
            continue
        return {
            "canvas": rgb_out,
            "step_mask": dilated,
            "mechanism": actual_mech,
            "metrics": metrics,
        }
    return None


def _apply_color_edit(
    canvas: np.ndarray,
    base_objects: List[Dict[str, Any]],
    target_tier: str,
    edit_kind: str,
    occupied_bboxes: List[List[int]],
    occupied_union: np.ndarray,
    overlap_target_mask: Optional[np.ndarray],
    cfg: Dict[str, Any],
    rng: random.Random,
) -> Optional[Dict[str, Any]]:
    h, w = canvas.shape[:2]
    ce_cfg = cfg["color_edit"]
    tau = float(ce_cfg["pixel_threshold_tau"])
    min_de = float(ce_cfg["min_mean_delta_e"])
    max_retries = int(ce_cfg["max_retries"])

    cand_masks: List[np.ndarray] = []
    if overlap_target_mask is not None:
        cand_masks.append(overlap_target_mask.copy())
    else:
        sorted_objs = sorted(
            base_objects,
            key=lambda o: (0 if o["scale_tier"] == target_tier else 1, -o["mean_saturation"], -o["rgb_std"]),
        )
        for obj in sorted_objs:
            m = read_mask(obj["mask_path"])
            mb = tight_bbox(m > 127)
            if mb is None:
                continue
            if any(bbox_iou(mb, ob) > 0.0 for ob in occupied_bboxes):
                continue
            if ((m > 127) & (occupied_union > 127)).any():
                continue
            cand_masks.append(m)
        synth_m = _synthesize_free_region_mask(canvas, target_tier, occupied_bboxes, occupied_union, cfg, rng)
        if synth_m is not None:
            cand_masks.append(synth_m)

    for cand_mask in cand_masks[:10]:
        base_metrics = mask_metrics(cand_mask, cfg)
        if base_metrics is None:
            continue

        k = 3 if base_metrics["scale_tier"] == "micro" else 5
        alpha = cv2.GaussianBlur(cand_mask.astype(np.float32) / 255.0, (k, k), 0)[..., None]

        for attempt in range(max_retries):
            cur_kind = edit_kind
            # Escalate strength on retry; if hue/sat fails on neutral gray object, switch to tint/gamma
            strength = 1.0 + 0.45 * attempt
            if attempt >= 2 and cur_kind in ("hue", "saturation"):
                cur_kind = "lab_tint" if edit_kind == "lab_tint" else "brightness_gamma"

            edited = canvas.copy()
            if cur_kind == "hue":
                hsv = cv2.cvtColor(canvas, cv2.COLOR_RGB2HSV).astype(np.int16)
                dh = int(round(rng.choice([-1, 1]) * rng.randint(28, 72)))
                hsv[..., 0] = (hsv[..., 0] + dh) % 180
                # Ensure desaturated neutral pixels gain slight color shift if needed
                hsv[..., 1] = np.clip(hsv[..., 1] + int(22 * strength), 0, 255)
                edited = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
            elif cur_kind == "saturation":
                hsv = cv2.cvtColor(canvas, cv2.COLOR_RGB2HSV).astype(np.float32)
                mean_s = float(hsv[..., 1][cand_mask > 127].mean())
                if mean_s > 125:
                    factor = max(0.15, 0.45 / strength)
                else:
                    factor = min(3.2, 1.85 * strength)
                hsv[..., 1] = np.clip(hsv[..., 1] * factor + (18.0 if mean_s < 40 else 0.0), 0, 255)
                edited = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
            elif cur_kind == "brightness_gamma":
                gamma = rng.choice([max(0.38, 0.58 / strength), min(2.4, 1.75 * strength)])
                lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.float32)
                edited = np.clip(lut[canvas], 0, 255).astype(np.uint8)
            else:  # lab_tint
                lab = cv2.cvtColor(canvas, cv2.COLOR_RGB2LAB).astype(np.float32)
                da = rng.choice([-1, 1]) * rng.uniform(20.0, 34.0) * min(1.8, strength)
                db = rng.choice([-1, 1]) * rng.uniform(18.0, 32.0) * min(1.8, strength)
                lab[..., 1] = np.clip(lab[..., 1] + da, 0, 255)
                lab[..., 2] = np.clip(lab[..., 2] + db, 0, 255)
                edited = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)

            blended = np.clip(alpha * edited.astype(np.float32) + (1.0 - alpha) * canvas.astype(np.float32), 0, 255).astype(np.uint8)
            delta_e = compute_delta_e_ab(canvas, blended)
            step_bool = (cand_mask > 127) & (delta_e > tau)
            if not step_bool.any():
                continue

            step_mask = keep_largest_valid_components((step_bool.astype(np.uint8) * 255), min_component_px=24)
            metrics = mask_metrics(step_mask, cfg)
            if metrics is None:
                continue
            mean_de = float(delta_e[step_mask > 127].mean())
            if mean_de < min_de:
                continue

            return {
                "canvas": blended,
                "step_mask": step_mask,
                "mechanism": f"color_{cur_kind}",
                "edit_kind": cur_kind,
                "mean_delta_E": round(mean_de, 2),
                "metrics": metrics,
            }
    return None


def _build_shard_pools(
    sources_used: List[Dict[str, Any]], objects_by_src: Dict[str, List[Dict[str, Any]]], cfg: Dict[str, Any]
) -> Tuple[List[List[Dict[str, Any]]], List[List[Dict[str, Any]]]]:
    """Partition sources into disjoint multi-domain shards for in-domain vs OOD."""
    ood_cfg = cfg["ood_holdout"]
    n_in = int(ood_cfg["num_in_domain_shards"])
    n_ood = int(ood_cfg["num_ood_shards"])
    ood_frac = float(ood_cfg["target_fraction"])

    # Group by source_group_id so Columbia camera scenes never split across shards
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for src in sources_used:
        groups[src["source_group_id"]].append(src)

    in_groups_by_dom: Dict[str, List[List[Dict[str, Any]]]] = defaultdict(list)
    ood_groups_by_dom: Dict[str, List[List[Dict[str, Any]]]] = defaultdict(list)

    for gid, members in sorted(groups.items()):
        dom = members[0]["domain"]
        if any(m.get("ood_candidate") for m in members):
            ood_groups_by_dom[dom].append(members)
        else:
            in_groups_by_dom[dom].append(members)

    # Hold out a matching fraction of coco_2017 and coverage_au groups for OOD
    for dom in ("coco_2017", "coverage_au"):
        pool = in_groups_by_dom[dom]
        n_hold = max(2, int(round(len(pool) * ood_frac)))
        ood_groups_by_dom[dom].extend(pool[:n_hold])
        in_groups_by_dom[dom] = pool[n_hold:]

    in_shards: List[List[Dict[str, Any]]] = [[] for _ in range(n_in)]
    ood_shards: List[List[Dict[str, Any]]] = [[] for _ in range(n_ood)]

    for dom, grp_list in in_groups_by_dom.items():
        for i, grp in enumerate(grp_list):
            in_shards[i % n_in].extend(grp)
    for dom, grp_list in ood_groups_by_dom.items():
        for i, grp in enumerate(grp_list):
            ood_shards[i % n_ood].extend(grp)

    # Filter out shards missing sources with objects
    in_shards = [s for s in in_shards if s]
    ood_shards = [s for s in ood_shards if s]
    return in_shards, ood_shards


def _compute_step_overlaps(steps: List[Dict[str, Any]], step_masks: List[np.ndarray]) -> None:
    """Populate overlaps_with_steps accurately from actual saved masks."""
    for i in range(len(steps)):
        ov = []
        m_i = step_masks[i] > 127
        for j in range(len(steps)):
            if i == j:
                continue
            m_j = step_masks[j] > 127
            if (m_i & m_j).any():
                ov.append(steps[j]["step"])
        steps[i]["overlaps_with_steps"] = sorted(ov)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 03: Synthesize multi-step manipulations.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--profile", type=str, default="pilot", choices=["pilot", "production"])
    parser.add_argument("--use-live-ai-inpaint", action="store_true", help="Use live GPU LaMa/SD inpainting (Phase 2 Colab).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    rng = random.Random(int(cfg["project"]["random_seed"]))
    ai_cache = _load_ai_inpaint_cache(cfg)
    live_ai = LiveAIInpainter(enabled=args.use_live_ai_inpaint)
    has_ai_removal = bool(ai_cache) or args.use_live_ai_inpaint
    prof = cfg["profiles"][args.profile]
    total_images = int(prof["total_images"])

    objects_payload = read_json(resolve_mmid_path(cfg["paths"]["objects_index_path"]))
    sources_used = objects_payload["sources_used"]
    src_by_id = {s["source_id"]: s for s in sources_used}

    objects_by_src: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for obj in objects_payload["objects"]:
        # Attach image_path to donor object metadata for direct reading
        obj["image_path"] = src_by_id[obj["source_id"]]["image_path"]
        objects_by_src[obj["source_id"]].append(obj)

    in_shards, ood_shards = _build_shard_pools(sources_used, objects_by_src, cfg)

    # Build deterministic sample plan covering cardinalities (0, 1, 2, 3, 4), domains, and OOD
    n_ood = max(8, int(round(total_images * float(cfg["ood_holdout"]["target_fraction"]))))
    n_in = total_images - n_ood

    def make_card_schedule(n_items: int) -> List[int]:
        cards: List[int] = []
        weights = cfg["cardinality_weights"]
        for k_str, w in weights.items():
            cards.extend([int(k_str)] * int(round(float(w) * n_items)))
        while len(cards) < n_items:
            cards.append(2)
        cards = cards[:n_items]
        rng.shuffle(cards)
        return cards

    plan: List[Dict[str, Any]] = []
    domains = cfg["domains"]
    for cohort, n_items, shards in [("in_domain", n_in, in_shards), ("ood", n_ood, ood_shards)]:
        cards = make_card_schedule(n_items)
        multi_indices = [idx for idx, c in enumerate(cards) if c >= 2]
        n_overlap = int(round(float(cfg["multi_edit_overlap_ratio"]) * len(multi_indices)))
        overlap_set = set(rng.sample(multi_indices, k=min(n_overlap, len(multi_indices))))
        for idx, card in enumerate(cards):
            plan.append(
                {
                    "cohort": cohort,
                    "is_ood": cohort == "ood",
                    "num_edits": card,
                    "overlap_requested": idx in overlap_set,
                    "preferred_domain": domains[idx % len(domains)],
                    "shards": shards,
                }
            )
    rng.shuffle(plan)

    staging_root = resolve_mmid_path(cfg["paths"]["synth_staging_dir"])
    raw_img_dir = staging_root / "orig_raw"
    tampered_img_dir = staging_root / "tampered_raw"
    raw_mask_dir = staging_root / "masks_raw"
    raw_img_dir.mkdir(parents=True, exist_ok=True)
    tampered_img_dir.mkdir(parents=True, exist_ok=True)
    raw_mask_dir.mkdir(parents=True, exist_ok=True)

    manip_types = list(cfg["manipulation_weights"].keys())
    manip_weights = [float(cfg["manipulation_weights"][m]) for m in manip_types]
    tier_names = list(cfg["scale_tiers"]["target_weights"].keys())
    tier_weights = [float(cfg["scale_tiers"]["target_weights"][t]) for t in tier_names]

    donor_img_cache: Dict[str, np.ndarray] = {}
    staging_records: List[Dict[str, Any]] = []
    single_edit_rot = 0
    single_tier_rot = 0

    print(f"=== Stage 03: Synthesize {len(plan)} Samples (in_shards={len(in_shards)}, ood_shards={len(ood_shards)}) ===")
    for img_idx, spec in enumerate(tqdm(plan, desc="Synthesizing samples")):
        image_id = f"mmid2_{img_idx:06d}"
        cohort_key = "ood" if spec["is_ood"] else "in_domain"
        shards = spec["shards"]

        # Pick shard & base source matching preferred domain
        shard = shards[img_idx % len(shards)]
        dom_cands = [s for s in shard if s["domain"] == spec["preferred_domain"]]
        if not dom_cands:
            dom_cands = shard
        base_src = rng.choice(dom_cands)

        orig_rgb = read_rgb(base_src["image_path"])
        canvas = orig_rgb.copy()
        h, w = canvas.shape[:2]

        orig_raw_path = raw_img_dir / f"{image_id}.png"
        write_png_rgb(orig_raw_path, orig_rgb)

        base_source_ids = [base_src["source_id"]]
        base_group_ids = [base_src["source_group_id"]]

        # Donor pool strictly from OTHER source_group_ids inside the same shard
        donor_pool = [
            obj
            for s in shard
            if s["source_group_id"] != base_src["source_group_id"]
            for obj in objects_by_src.get(s["source_id"], [])
        ]
        base_objects = objects_by_src.get(base_src["source_id"], [])

        steps_meta: List[Dict[str, Any]] = []
        step_masks_for_overlap: List[np.ndarray] = []
        occupied_bboxes: List[List[int]] = []
        occupied_union = np.zeros((h, w), dtype=np.uint8)

        n_target = int(spec["num_edits"])
        overlap_done = False

        for _ in range(n_target):
            s_num = len(steps_meta) + 1
            # Pick manipulation class (balanced rotation on 1-edit samples)
            if n_target == 1:
                m_type = manip_types[single_edit_rot % len(manip_types)]
                t_tier = tier_names[single_tier_rot % len(tier_names)]
                single_edit_rot += 1
                single_tier_rot += 1
            else:
                m_type = rng.choices(manip_types, weights=manip_weights, k=1)[0]
                t_tier = rng.choices(tier_names, weights=tier_weights, k=1)[0]

            # Decide if this step should force overlap with an earlier step
            overlap_target_mask: Optional[np.ndarray] = None
            if spec["overlap_requested"] and s_num >= 2 and not overlap_done and step_masks_for_overlap:
                overlap_target_mask = step_masks_for_overlap[rng.randrange(len(step_masks_for_overlap))]

            # Prefer color_edit or removal or splicing for guaranteed realistic overlap
            mechs = list(cfg["mechanisms"][cohort_key][m_type])
            if m_type == "removal" and has_ai_removal:
                if cohort_key == "in_domain":
                    mechs.extend(["lama", "lama"])
                else:
                    mechs.extend(["sd_inpaint", "sd_inpaint"])
            mech = rng.choice(mechs)

            result = None
            tried_types = [m_type] + [t for t in manip_types if t != m_type]
            for try_type in tried_types:
                try_mech = mech if try_type == m_type else rng.choice(cfg["mechanisms"][cohort_key][try_type])
                if try_type == "splicing" and donor_pool:
                    result = _apply_splicing(
                        canvas,
                        donor_pool,
                        donor_img_cache,
                        t_tier,
                        try_mech,
                        occupied_bboxes,
                        occupied_union,
                        overlap_target_mask,
                        cfg,
                        rng,
                    )
                elif try_type == "copy_move":
                    result = _apply_copy_move(
                        canvas,
                        base_objects,
                        t_tier,
                        try_mech,
                        occupied_bboxes,
                        occupied_union,
                        overlap_target_mask,
                        image_id,
                        s_num,
                        cfg,
                        rng,
                    )
                elif try_type == "removal":
                    result = _apply_removal(
                        canvas,
                        base_objects,
                        t_tier,
                        try_mech,
                        occupied_bboxes,
                        occupied_union,
                        overlap_target_mask,
                        cfg,
                        rng,
                        ai_cache=ai_cache,
                        live_ai=live_ai,
                    )
                elif try_type == "color_edit":
                    result = _apply_color_edit(
                        canvas,
                        base_objects,
                        t_tier,
                        try_mech,
                        occupied_bboxes,
                        occupied_union,
                        overlap_target_mask,
                        cfg,
                        rng,
                    )
                if result is not None:
                    m_type = try_type
                    break

            if result is None:
                continue

            canvas = result["canvas"]

            if m_type == "copy_move":
                src_m = result["source_mask"]
                tgt_m = result["target_mask"]
                src_p = raw_mask_dir / f"{image_id}_s{s_num}_copy_move_src.png"
                tgt_p = raw_mask_dir / f"{image_id}_s{s_num}_copy_move_tgt.png"
                write_png_mask(src_p, src_m)
                write_png_mask(tgt_p, tgt_m)
                step_masks_for_overlap.append(tgt_m)
                occupied_bboxes.extend([result["source_metrics"]["bbox"], result["target_metrics"]["bbox"]])
                occupied_union = np.maximum(occupied_union, np.maximum(src_m, tgt_m))

                steps_meta.append(
                    {
                        "step": s_num,
                        "type": "copy_move",
                        "mechanism": result["mechanism"],
                        "pair_id": result["pair_id"],
                        "transform": result["transform"],
                        "mask_path": tgt_p.resolve().as_posix(),
                        "source_mask_path": src_p.resolve().as_posix(),
                        "target_mask_path": tgt_p.resolve().as_posix(),
                        "roles": {
                            "source": {
                                "role": "source",
                                "pair_id": result["pair_id"],
                                "mask_path": src_p.resolve().as_posix(),
                                **result["source_metrics"],
                            },
                            "target": {
                                "role": "target",
                                "pair_id": result["pair_id"],
                                "mask_path": tgt_p.resolve().as_posix(),
                                **result["target_metrics"],
                            },
                        },
                        "source_bbox": result["source_metrics"]["bbox"],
                        "target_bbox": result["target_metrics"]["bbox"],
                        **result["target_metrics"],
                        "overlaps_with_steps": [],
                    }
                )
            else:
                st_m = result["step_mask"]
                st_p = raw_mask_dir / f"{image_id}_s{s_num}_{m_type}.png"
                write_png_mask(st_p, st_m)
                step_masks_for_overlap.append(st_m)
                occupied_bboxes.append(result["metrics"]["bbox"])
                occupied_union = np.maximum(occupied_union, st_m)

                entry: Dict[str, Any] = {
                    "step": s_num,
                    "type": m_type,
                    "mechanism": result["mechanism"],
                    "mask_path": st_p.resolve().as_posix(),
                    **result["metrics"],
                    "overlaps_with_steps": [],
                }
                if m_type == "splicing":
                    entry["donor_source_id"] = result["donor_source_id"]
                    entry["blending_mode"] = result["blending_mode"]
                    if result["donor_source_id"] not in base_source_ids:
                        base_source_ids.append(result["donor_source_id"])
                    if result["donor_group_id"] not in base_group_ids:
                        base_group_ids.append(result["donor_group_id"])
                elif m_type == "color_edit":
                    entry["edit_kind"] = result["edit_kind"]
                    entry["mean_delta_E"] = result["mean_delta_E"]

                steps_meta.append(entry)

            if overlap_target_mask is not None:
                overlap_done = True

        # Renumber steps cleanly 1..len(steps_meta) if any step skipped
        for k_idx, st in enumerate(steps_meta, start=1):
            st["step"] = k_idx
        _compute_step_overlaps(steps_meta, step_masks_for_overlap)
        has_overlap = any(len(st["overlaps_with_steps"]) > 0 for st in steps_meta)

        tampered_raw_path = tampered_img_dir / f"{image_id}.png"
        write_png_rgb(tampered_raw_path, canvas)

        staging_records.append(
            {
                "image_id": image_id,
                "orig_raw_path": orig_raw_path.resolve().as_posix(),
                "tampered_raw_path": tampered_raw_path.resolve().as_posix(),
                "source_domain": base_src["domain"],
                "camera_model": base_src["camera_model"],
                "is_ood": bool(spec["is_ood"]),
                "base_source_ids": base_source_ids,
                "base_group_ids": base_group_ids,
                "resolution": [int(w), int(h)],
                "num_edits": len(steps_meta),
                "has_overlap": has_overlap,
                "steps": steps_meta,
            }
        )

        # Keep donor RGB cache bounded to stay gentle on 8GB RAM
        if len(donor_img_cache) > 40:
            donor_img_cache.clear()
            gc.collect()

    out_path = resolve_mmid_path(cfg["paths"]["staging_manifest_path"])
    write_json(out_path, {"records": staging_records})
    print(f"[03_synth] Staged {len(staging_records)} samples -> {out_path}")


if __name__ == "__main__":
    main()
