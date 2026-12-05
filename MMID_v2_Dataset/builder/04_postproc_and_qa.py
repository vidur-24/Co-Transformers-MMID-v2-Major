"""Stage 04: Unified clean/degraded export, benign global postproc, automated QA gatekeepers, and 4-panel QA sheets."""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    extract_boundary_edge,
    load_config,
    mask_metrics,
    read_json,
    read_label_mask,
    read_mask,
    read_rgb,
    resolve_mmid_path,
    tight_bbox,
    to_workspace_rel,
    write_json,
    write_png_mask,
    write_png_paletted_mask,
    write_png_rgb,
)


def _apply_benign_global_postproc(
    img_rgb: np.ndarray, mode_name: str, rng: random.Random
) -> Tuple[np.ndarray, str]:
    """Apply identical benign global transforms across 0-edit and tampered images."""
    if mode_name == "none_lossless":
        return img_rgb.copy(), "none_lossless"
    if mode_name.startswith("jpeg_q"):
        q = int(mode_name.split("jpeg_q")[1])
        buf = io.BytesIO()
        Image.fromarray(img_rgb, mode="RGB").save(buf, format="JPEG", quality=q)
        buf.seek(0)
        with Image.open(buf) as decoded:
            return np.array(decoded.convert("RGB"), dtype=np.uint8), mode_name
    if mode_name == "gamma_subtle":
        gamma = round(rng.uniform(0.95, 1.05), 3)
        lut = np.array([((i / 255.0) ** gamma) * 255.0 for i in range(256)], dtype=np.float32)
        out = np.clip(lut[img_rgb], 0, 255).astype(np.uint8)
        return out, f"gamma_{gamma}"
    return img_rgb.copy(), "none_lossless"


def _apply_degraded_mirror(
    img_rgb: np.ndarray, out_path: Path, cfg: Dict[str, Any], rng: random.Random
) -> None:
    """Create wild degraded mirror (resize down/up + optional blur/noise + JPEG)."""
    d_cfg = cfg["degraded_mirror"]
    h, w = img_rgb.shape[:2]
    scale = rng.uniform(float(d_cfg["resize_scale_range"][0]), float(d_cfg["resize_scale_range"][1]))
    dw, dh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    tmp = cv2.resize(img_rgb, (dw, dh), interpolation=cv2.INTER_AREA)
    tmp = cv2.resize(tmp, (w, h), interpolation=cv2.INTER_LINEAR)

    if rng.random() < float(d_cfg["blur_prob"]):
        sigma = rng.uniform(0.45, 0.95)
        tmp = cv2.GaussianBlur(tmp, (3, 3), sigmaX=sigma)
    if rng.random() < float(d_cfg["noise_prob"]):
        ns = rng.uniform(float(d_cfg["noise_sigma_range"][0]), float(d_cfg["noise_sigma_range"][1]))
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, ns, size=tmp.shape)
        tmp = np.clip(tmp.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    q = rng.randint(int(d_cfg["jpeg_quality_range"][0]), int(d_cfg["jpeg_quality_range"][1]))
    out_resolved = resolve_mmid_path(out_path)
    out_resolved.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(tmp, mode="RGB").save(out_resolved, format="JPEG", quality=q)


def _letterbox_square(arr: np.ndarray, size: int = 340, pad_val: int = 24) -> np.ndarray:
    h, w = arr.shape[:2]
    scale = min(size / max(1, w), size / max(1, h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_NEAREST if arr.ndim == 2 else cv2.INTER_AREA)
    if arr.ndim == 2:
        canvas = np.full((size, size), pad_val, dtype=np.uint8)
    else:
        canvas = np.full((size, size, 3), pad_val, dtype=np.uint8)
    x0, y0 = (size - nw) // 2, (size - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def _pick_focal_roi(
    steps: List[Dict[str, Any]], h: int, w: int
) -> Tuple[int, int, int, int]:
    """Pick square ROI focusing on micro / overlapping / primary edit with context padding."""
    if not steps:
        side = min(h, w, 256)
        cx, cy = w // 2, h // 2
        return max(0, cx - side // 2), max(0, cy - side // 2), side, side

    # Prioritize micro edit first, then overlapping step, then step 1
    chosen = steps[0]
    for st in steps:
        if st["scale_tier"] == "micro":
            chosen = st
            break
        if st.get("overlaps_with_steps"):
            chosen = st

    bx, by, bw, bh = chosen["bbox"]
    cx, cy = bx + bw // 2, by + bh // 2
    side = max(int(max(bw, bh) * 2.2), 72)
    side = min(side, min(h, w))
    x0 = int(np.clip(cx - side // 2, 0, max(0, w - side)))
    y0 = int(np.clip(cy - side // 2, 0, max(0, h - side)))
    return x0, y0, side, side


def _render_qa_sheet(
    orig_raw: np.ndarray,
    tampered_raw: np.ndarray,
    clean_rgb: np.ndarray,
    steps: List[Dict[str, Any]],
    step_masks_loaded: List[Dict[str, np.ndarray]],
    binary_mask: Optional[np.ndarray],
    composite_edge: Optional[np.ndarray],
    record: Dict[str, Any],
    out_path: Path,
) -> None:
    """Render 4-panel zoomed QA grid: Full | Zoomed Before/After | 10x Diff | Mask & Edges."""
    h, w = clean_rgb.shape[:2]
    panel_sz = 340
    header_h = 46
    label_h = 26
    gap = 10

    step_colors = [
        (255, 75, 75),    # s1: red
        (75, 235, 110),   # s2: green
        (80, 170, 255),   # s3: blue
        (235, 110, 255),  # s4: magenta
    ]

    # Panel 1: Full clean image with annotated bboxes
    full_annot = clean_rgb.copy()
    for idx, st in enumerate(steps):
        col = step_colors[idx % len(step_colors)]
        bx, by, bw, bh = st["bbox"]
        cv2.rectangle(full_annot, (bx, by), (bx + bw, by + bh), col, 2)
        if st["type"] == "copy_move" and "source_bbox" in st:
            sbx, sby, sbw, sbh = st["source_bbox"]
            cv2.rectangle(full_annot, (sbx, sby), (sbx + sbw, sby + sbh), (255, 220, 60), 2)
    p1 = _letterbox_square(full_annot, panel_sz)

    # Focal ROI for zoomed Panels 2, 3, 4
    rx, ry, rw, rh = _pick_focal_roi(steps, h, w)
    crop_before = orig_raw[ry : ry + rh, rx : rx + rw]
    crop_after = clean_rgb[ry : ry + rh, rx : rx + rw]
    crop_tamp_raw = tampered_raw[ry : ry + rh, rx : rx + rw]

    # Panel 2: Zoomed Before (left) | After (right) inside 340x340 preserving square aspect
    half = (panel_sz - 16) // 2
    zb = cv2.resize(crop_before, (half, half), interpolation=cv2.INTER_NEAREST if rw < 100 else cv2.INTER_AREA)
    za = cv2.resize(crop_after, (half, half), interpolation=cv2.INTER_NEAREST if rw < 100 else cv2.INTER_AREA)
    p2 = np.full((panel_sz, panel_sz, 3), 24, dtype=np.uint8)
    y_off = (panel_sz - half) // 2
    p2[y_off : y_off + half, 4 : 4 + half] = zb
    p2[y_off : y_off + half, 12 + half : 12 + 2 * half] = za
    p2_pil = Image.fromarray(p2)
    d2 = ImageDraw.Draw(p2_pil)
    d2.text((8, max(6, y_off - 16)), "BEFORE (orig)", fill=(220, 220, 220))
    d2.text((16 + half, max(6, y_off - 16)), "AFTER (final)", fill=(130, 255, 160))
    p2 = np.array(p2_pil)

    # Panel 3: 10x amplified diff on zoomed ROI (raw pre-global diff isolates local edit cleanly)
    diff_10x = np.clip(
        10.0 * np.abs(crop_tamp_raw.astype(np.float32) - crop_before.astype(np.float32)),
        0.0,
        255.0,
    ).astype(np.uint8)
    p3 = cv2.resize(diff_10x, (panel_sz, panel_sz), interpolation=cv2.INTER_NEAREST if rw < 120 else cv2.INTER_AREA)

    # Panel 4: Color-coded zoomed step mask overlay + overlap highlight + full binary inset
    mask_vis = np.zeros((rh, rw, 3), dtype=np.uint8)
    overlap_acc = np.zeros((rh, rw), dtype=np.int32)
    for idx, m_dict in enumerate(step_masks_loaded):
        col = np.array(step_colors[idx % len(step_colors)], dtype=np.uint8)
        tgt_crop = m_dict["target"][ry : ry + rh, rx : rx + rw] > 127
        mask_vis[tgt_crop] = col
        overlap_acc[tgt_crop] += 1
        if "source" in m_dict:
            src_crop = m_dict["source"][ry : ry + rh, rx : rx + rw] > 127
            # Mark copy-move source in amber stripes/tint
            mask_vis[src_crop & (~tgt_crop)] = np.array([255, 210, 50], dtype=np.uint8)
    # Highlight multi-step overlap pixels in bright cyan-white and overlay ground-truth edge contour
    mask_vis[overlap_acc >= 2] = np.array([220, 255, 255], dtype=np.uint8)
    if composite_edge is not None:
        edge_crop = composite_edge[ry : ry + rh, rx : rx + rw] > 127
        mask_vis[edge_crop] = np.array([255, 255, 160], dtype=np.uint8)
    p4 = cv2.resize(mask_vis, (panel_sz, panel_sz), interpolation=cv2.INTER_NEAREST)

    # Add small full-image binary mask inset in bottom-right corner of Panel 4
    if binary_mask is not None:
        inset_sz = 76
        inset = cv2.resize(binary_mask, (inset_sz, inset_sz), interpolation=cv2.INTER_NEAREST)
        inset_rgb = np.stack([inset, inset, inset], axis=-1)
        p4[panel_sz - inset_sz - 6 : panel_sz - 6, panel_sz - inset_sz - 6 : panel_sz - 6] = inset_rgb
        cv2.rectangle(
            p4,
            (panel_sz - inset_sz - 7, panel_sz - inset_sz - 7),
            (panel_sz - 5, panel_sz - 5),
            (180, 180, 180),
            1,
        )

    total_w = 4 * panel_sz + 5 * gap
    total_h = header_h + label_h + panel_sz + gap
    sheet = Image.new("RGB", (total_w, total_h), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)

    tiers = [s["scale_tier"] for s in steps]
    types = [s["type"] for s in steps]
    title = (
        f"{record['image_id']} | domain={record['source_domain']} | edits={record['num_edits']} "
        f"| overlap={record['has_overlap']} | types={types} | tiers={tiers} | global={record['global_postproc']}"
    )
    draw.text((gap, 10), title[:155], fill=(240, 244, 250))
    if len(title) > 155:
        draw.text((gap, 26), title[155:310], fill=(200, 210, 225))

    panels = [
        ("1. Full Image", p1),
        (f"2. Zoomed ROI ({rw}x{rh})", p2),
        ("3. 10x Amplified Diff", p3),
        ("4. Step Masks + Edges (Inset=Full)", p4),
    ]
    for i, (lbl, p_arr) in enumerate(panels):
        px = gap + i * (panel_sz + gap)
        draw.text((px, header_h + 4), lbl, fill=(190, 220, 255))
        sheet.paste(Image.fromarray(p_arr, mode="RGB"), (px, header_h + label_h))

    resolved_out = resolve_mmid_path(out_path)
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(resolved_out, format="PNG")


def _recolor_existing_multiclass(cfg: Dict[str, Any]) -> None:
    """Upgrade existing masks/multiclass_latest/*.png to PASCAL-style indexed palette PNGs."""
    mc_dir = resolve_mmid_path(cfg["paths"]["multiclass_masks_dir"])
    files = sorted(mc_dir.glob("*.png"))
    if not files:
        print(f"[04_qa] No files found in {mc_dir}")
        return
    for p in tqdm(files, desc="Applying color palette to multiclass_latest"):
        raw_ids = read_label_mask(p)
        write_png_paletted_mask(p, raw_ids, cfg)
        chk = read_label_mask(p)
        if not np.array_equal(raw_ids, chk):
            raise RuntimeError(f"Class ID mismatch after palette conversion on {p}")
    print(f"[04_qa] Converted & verified {len(files)} color-coded multiclass masks -> {mc_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 04: Export clean/degraded images, masks, QA checks & QA sheets.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--profile", type=str, default="pilot", choices=["pilot", "production"])
    parser.add_argument("--recolor-multiclass", action="store_true", help="Convert existing masks/multiclass_latest PNGs to color-coded indexed PNGs.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.recolor_multiclass:
        _recolor_existing_multiclass(cfg)
        return
    rng = random.Random(int(cfg["project"]["random_seed"]) + 404)
    prof = cfg["profiles"][args.profile]
    max_qa_sheets = int(prof["qa_sheets_max_count"])

    staging = read_json(resolve_mmid_path(cfg["paths"]["staging_manifest_path"]))["records"]
    clean_dir = resolve_mmid_path(cfg["paths"]["clean_images_dir"])
    degraded_dir = resolve_mmid_path(cfg["paths"]["degraded_images_dir"])
    bin_mask_dir = resolve_mmid_path(cfg["paths"]["binary_masks_dir"])
    mc_mask_dir = resolve_mmid_path(cfg["paths"]["multiclass_masks_dir"])
    step_mask_dir = resolve_mmid_path(cfg["paths"]["step_masks_dir"])
    edge_comp_dir = resolve_mmid_path(cfg["paths"]["edges_composite_dir"])
    edge_step_dir = resolve_mmid_path(cfg["paths"]["edges_steps_dir"])
    qa_sheet_dir = resolve_mmid_path(cfg["paths"]["qa_sheets_dir"])

    for d in (
        clean_dir,
        degraded_dir,
        bin_mask_dir,
        mc_mask_dir,
        step_mask_dir,
        edge_comp_dir,
        edge_step_dir,
        qa_sheet_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    gp_options = [opt["name"] for opt in cfg["global_postproc"]["options"]]
    gp_weights = [float(opt["weight"]) for opt in cfg["global_postproc"]["options"]]
    class_ids = cfg["class_ids"]

    qa_passed: List[Dict[str, Any]] = []
    qa_failures: List[Dict[str, Any]] = []
    tier_counts: Counter = Counter()
    type_counts: Counter = Counter()
    card_counts: Counter = Counter()
    domain_counts: Counter = Counter()

    print(f"=== Stage 04: Unified Export, Automated QA & 4-Panel QA Sheets ({len(staging)} samples) ===")
    for idx, rec in enumerate(tqdm(staging, desc="Postproc & QA")):
        image_id = rec["image_id"]
        orig_raw = read_rgb(rec["orig_raw_path"])
        tampered_raw = read_rgb(rec["tampered_raw_path"])
        h, w = tampered_raw.shape[:2]

        # 1. Identical clean export + optional benign global postproc for BOTH 0-edit and tampered
        gp_choice = rng.choices(gp_options, weights=gp_weights, k=1)[0]
        clean_rgb, gp_tag = _apply_benign_global_postproc(tampered_raw, gp_choice, rng)
        clean_path = clean_dir / f"{image_id}.png"
        write_png_rgb(clean_path, clean_rgb)

        # 2. Degraded wild mirror
        degraded_path = degraded_dir / f"{image_id}.jpg"
        _apply_degraded_mirror(clean_rgb, degraded_path, cfg, rng)

        # 3. Export final ground-truth masks, boundary edge masks & prepare QA check
        binary_mask = np.zeros((h, w), dtype=np.uint8)
        mc_mask = np.zeros((h, w), dtype=np.uint8)
        comp_edge = np.zeros((h, w), dtype=np.uint8)
        binary_path = bin_mask_dir / f"{image_id}.png"
        mc_path = mc_mask_dir / f"{image_id}.png"
        comp_edge_path = edge_comp_dir / f"{image_id}.png"
        exported_steps: List[Dict[str, Any]] = []
        loaded_step_masks: List[Dict[str, np.ndarray]] = []
        step_edges_to_verify: List[np.ndarray] = []
        failure_reasons: List[str] = []

        if rec["num_edits"] > 0:
            for st in rec["steps"]:
                s_num = int(st["step"])
                m_type = st["type"]
                cls_id = int(class_ids[m_type])
                st_out = dict(st)

                if m_type == "copy_move":
                    src_m = read_mask(st["source_mask_path"])
                    tgt_m = read_mask(st["target_mask_path"])
                    src_dest = step_mask_dir / f"{image_id}_s{s_num}_copy_move_src.png"
                    tgt_dest = step_mask_dir / f"{image_id}_s{s_num}_copy_move_tgt.png"
                    write_png_mask(src_dest, src_m)
                    write_png_mask(tgt_dest, tgt_m)

                    src_tier = st.get("roles", {}).get("source", {}).get("scale_tier", st["scale_tier"])
                    src_edge = extract_boundary_edge(src_m, src_tier, cfg)
                    tgt_edge = extract_boundary_edge(tgt_m, st["scale_tier"], cfg)
                    src_edge_dest = edge_step_dir / f"{image_id}_s{s_num}_copy_move_src.png"
                    tgt_edge_dest = edge_step_dir / f"{image_id}_s{s_num}_copy_move_tgt.png"
                    write_png_mask(src_edge_dest, src_edge)
                    write_png_mask(tgt_edge_dest, tgt_edge)

                    if mask_metrics(src_m, cfg) is None or mask_metrics(tgt_m, cfg) is None:
                        failure_reasons.append(f"s{s_num}_copy_move_below_floor")
                    if ((src_m > 127) & (tgt_m > 127)).any():
                        failure_reasons.append(f"s{s_num}_copy_move_self_overlap")
                    if not st.get("pair_id"):
                        failure_reasons.append(f"s{s_num}_copy_move_missing_pair_id")
                    if not (src_edge > 127).any() or not (tgt_edge > 127).any():
                        failure_reasons.append(f"s{s_num}_copy_move_empty_edge")

                    binary_mask = np.maximum(binary_mask, tgt_m)
                    mc_mask[tgt_m > 127] = cls_id
                    comp_edge = np.maximum(comp_edge, tgt_edge)
                    step_edges_to_verify.append(tgt_edge)
                    loaded_step_masks.append({"target": tgt_m, "source": src_m})

                    st_out["mask_path"] = to_workspace_rel(tgt_dest)
                    st_out["edge_path"] = to_workspace_rel(tgt_edge_dest)
                    st_out["source_mask_path"] = to_workspace_rel(src_dest)
                    st_out["target_mask_path"] = to_workspace_rel(tgt_dest)
                    st_out["source_edge_path"] = to_workspace_rel(src_edge_dest)
                    st_out["target_edge_path"] = to_workspace_rel(tgt_edge_dest)
                    st_out["roles"]["source"]["mask_path"] = to_workspace_rel(src_dest)
                    st_out["roles"]["source"]["edge_path"] = to_workspace_rel(src_edge_dest)
                    st_out["roles"]["target"]["mask_path"] = to_workspace_rel(tgt_dest)
                    st_out["roles"]["target"]["edge_path"] = to_workspace_rel(tgt_edge_dest)
                else:
                    m_arr = read_mask(st["mask_path"])
                    m_dest = step_mask_dir / f"{image_id}_s{s_num}_{m_type}.png"
                    write_png_mask(m_dest, m_arr)

                    step_edge = extract_boundary_edge(m_arr, st["scale_tier"], cfg)
                    edge_dest = edge_step_dir / f"{image_id}_s{s_num}_{m_type}.png"
                    write_png_mask(edge_dest, step_edge)

                    if mask_metrics(m_arr, cfg) is None:
                        failure_reasons.append(f"s{s_num}_{m_type}_below_floor")
                    if not (step_edge > 127).any():
                        failure_reasons.append(f"s{s_num}_{m_type}_empty_edge")
                    if m_type == "color_edit" and float(st.get("mean_delta_E", 0.0)) < float(cfg["color_edit"]["min_mean_delta_e"]):
                        failure_reasons.append(f"s{s_num}_color_edit_low_delta_e")

                    binary_mask = np.maximum(binary_mask, m_arr)
                    mc_mask[m_arr > 127] = cls_id
                    comp_edge = np.maximum(comp_edge, step_edge)
                    step_edges_to_verify.append(step_edge)
                    loaded_step_masks.append({"target": m_arr})
                    st_out["mask_path"] = to_workspace_rel(m_dest)
                    st_out["edge_path"] = to_workspace_rel(edge_dest)

                exported_steps.append(st_out)
                tier_counts[st["scale_tier"]] += 1
                type_counts[m_type] += 1

            # Composite edge = boundary(composite_mask) | union(step_edges) preserving internal overlap seams
            comp_outer_edge = extract_boundary_edge(binary_mask, "medium", cfg)
            comp_edge = np.maximum(comp_edge, comp_outer_edge)

            write_png_mask(binary_path, binary_mask)
            write_png_paletted_mask(mc_path, mc_mask, cfg)
            write_png_mask(comp_edge_path, comp_edge)

            # Re-read exported files from disk to validate real saved artifacts
            chk_clean = read_rgb(clean_path)
            chk_deg = read_rgb(degraded_path)
            chk_bin = read_mask(binary_path)
            chk_mc = read_label_mask(mc_path)
            chk_edge = read_mask(comp_edge_path)
            if (
                chk_clean.shape != (h, w, 3)
                or chk_deg.shape != (h, w, 3)
                or chk_bin.shape != (h, w)
                or chk_mc.shape != (h, w)
                or chk_edge.shape != (h, w)
            ):
                failure_reasons.append("shape_mismatch")
            if not np.array_equal(chk_mc, mc_mask):
                failure_reasons.append("multiclass_id_mismatch")
            if not (chk_bin > 127).any():
                failure_reasons.append("empty_binary_mask")
            if not (chk_edge > 127).any():
                failure_reasons.append("empty_composite_edge")
            for se in step_edges_to_verify:
                if ((se > 127) & ~(chk_edge > 127)).any():
                    failure_reasons.append("composite_edge_lost_step_boundary")
                    break
            # Confirm tampered pixels differ inside composite binary mask before global postproc
            raw_diff = np.abs(tampered_raw.astype(np.float32) - orig_raw.astype(np.float32))[chk_bin > 127].mean()
            if raw_diff < 1.0:
                failure_reasons.append(f"zero_tamper_diff({raw_diff:.2f})")
        else:
            # Explicit all-zero ground-truth masks and edge masks for 0-edit authentic controls
            write_png_mask(binary_path, binary_mask)
            write_png_paletted_mask(mc_path, mc_mask, cfg)
            write_png_mask(comp_edge_path, comp_edge)

            chk_clean = read_rgb(clean_path)
            chk_deg = read_rgb(degraded_path)
            chk_bin = read_mask(binary_path)
            chk_mc = read_label_mask(mc_path)
            chk_edge = read_mask(comp_edge_path)
            if (
                chk_clean.shape != (h, w, 3)
                or chk_deg.shape != (h, w, 3)
                or chk_bin.shape != (h, w)
                or chk_mc.shape != (h, w)
                or chk_edge.shape != (h, w)
            ):
                failure_reasons.append("authentic_shape_mismatch")
            if chk_bin.max() != 0 or chk_mc.max() != 0 or chk_edge.max() != 0:
                failure_reasons.append("authentic_nonzero_gt_mask_or_edge")
            if np.abs(tampered_raw.astype(np.int16) - orig_raw.astype(np.int16)).max() != 0:
                failure_reasons.append("authentic_nonzero_diff")

        final_rec = {
            "image_id": image_id,
            "image_path": to_workspace_rel(clean_path),
            "degraded_path": to_workspace_rel(degraded_path),
            "composite_mask_path": to_workspace_rel(binary_path),
            "composite_edge_path": to_workspace_rel(comp_edge_path),
            "binary_mask_path": to_workspace_rel(binary_path),
            "multiclass_latest_mask_path": to_workspace_rel(mc_path),
            "source_domain": rec["source_domain"],
            "camera_model": rec["camera_model"],
            "is_ood": bool(rec["is_ood"]),
            "base_source_ids": rec["base_source_ids"],
            "base_group_ids": rec["base_group_ids"],
            "resolution": [int(w), int(h)],
            "num_edits": int(rec["num_edits"]),
            "has_overlap": bool(rec["has_overlap"]),
            "global_postproc": [gp_tag],
            "steps": exported_steps,
        }

        if failure_reasons:
            qa_failures.append({"image_id": image_id, "reasons": failure_reasons})
            continue

        qa_passed.append(final_rec)
        card_counts[str(final_rec["num_edits"])] += 1
        domain_counts[final_rec["source_domain"]] += 1

        if len(qa_passed) <= max_qa_sheets:
            qa_path = qa_sheet_dir / f"{image_id}_qa.png"
            _render_qa_sheet(
                orig_raw,
                tampered_raw,
                clean_rgb,
                exported_steps,
                loaded_step_masks,
                binary_mask,
                comp_edge,
                final_rec,
                qa_path,
            )

    qa_report = {
        "total_staged": len(staging),
        "qa_passed": len(qa_passed),
        "qa_failed": len(qa_failures),
        "failures": qa_failures,
        "counts_by_cardinality": dict(sorted(card_counts.items())),
        "counts_by_domain": dict(sorted(domain_counts.items())),
        "steps_by_type": dict(sorted(type_counts.items())),
        "steps_by_scale_tier": dict(sorted(tier_counts.items())),
        "overlap_samples": sum(1 for r in qa_passed if r["has_overlap"]),
        "multi_edit_samples": sum(1 for r in qa_passed if r["num_edits"] >= 2),
        "ground_truth_masks_exported": len(qa_passed),
        "ground_truth_composite_edges_exported": len(qa_passed),
        "qa_sheets_generated": min(len(qa_passed), max_qa_sheets),
    }

    write_json(resolve_mmid_path(cfg["paths"]["qa_report_path"]), qa_report)
    write_json(resolve_mmid_path(cfg["paths"]["qa_passed_manifest_path"]), {"records": qa_passed})
    print("[04_qa] Automated QA Report:")
    print(json.dumps(qa_report, indent=2))
    if qa_failures:
        raise RuntimeError(f"QA Gatekeeper failed on {len(qa_failures)} samples: {qa_failures[:5]}")


if __name__ == "__main__":
    main()
