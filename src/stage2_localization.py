"""Stage 2: Classical DIP license plate localization, visualization, and IoU benchmark."""

from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from src.config import get_pyplot
from src.data_io import compute_iou, load_image, read_gt_boxes
from src.stage1_preprocess import preprocess_pipeline


def compute_blackhat(
    gray: np.ndarray,
    kernel_size: Tuple[int, int] = (15, 5),
    include_tophat: bool = False,
) -> np.ndarray:
    """Highlight dark characters on bright plate backgrounds via Morphological Black-Hat."""
    rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect_kernel)
    if include_tophat:
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, rect_kernel)
        blackhat = np.maximum(blackhat, (0.65 * tophat).astype(np.uint8))
    return blackhat


def compute_sobel_x(image: np.ndarray) -> np.ndarray:
    """Compute normalized absolute Sobel X gradient |Gx| (vertical character strokes)."""
    grad_x = cv2.Sobel(image, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=3)
    grad_x = np.absolute(grad_x)
    min_val, max_val = float(np.min(grad_x)), float(np.max(grad_x))
    if max_val - min_val < 1e-6:
        return np.zeros_like(image, dtype=np.uint8)
    scaled = 255.0 * ((grad_x - min_val) / (max_val - min_val))
    return scaled.astype(np.uint8)


def threshold_otsu(
    grad_x: np.ndarray,
    blur_ksize: Tuple[int, int] = (5, 5),
) -> Tuple[np.ndarray, float]:
    """Lightly smooth gradient map and binarize automatically using Otsu's method."""
    blurred = cv2.GaussianBlur(grad_x, blur_ksize, 0)
    thresh_val, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return binary, float(thresh_val)


def build_dual_morphology_masks(
    binary: np.ndarray,
    wide_close_kernel: Tuple[int, int] = (21, 5),
    compact_horiz_kernel: Tuple[int, int] = (15, 5),
    compact_vert_kernel: Tuple[int, int] = (7, 11),
) -> Dict[str, np.ndarray]:
    """Build complementary 1-line (wide) and 2-line (compact) morphological masks."""
    open_small = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    open_med = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

    # Pass A: 1-line English-oriented wide closing
    k_wide = cv2.getStructuringElement(cv2.MORPH_RECT, wide_close_kernel)
    wide_mask = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_wide)
    wide_mask = cv2.morphologyEx(wide_mask, cv2.MORPH_OPEN, open_small, iterations=1)
    wide_mask = cv2.dilate(wide_mask, open_small, iterations=1)

    # Pass B: 2-line Bengali-oriented compact closing (bridges inter-line gap)
    k_ch = cv2.getStructuringElement(cv2.MORPH_RECT, compact_horiz_kernel)
    k_cv = cv2.getStructuringElement(cv2.MORPH_RECT, compact_vert_kernel)
    compact_mask = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_ch)
    compact_mask = cv2.morphologyEx(compact_mask, cv2.MORPH_CLOSE, k_cv)
    compact_mask = cv2.morphologyEx(compact_mask, cv2.MORPH_OPEN, open_med, iterations=1)

    return {
        "wide": wide_mask,
        "compact": compact_mask,
        "combined": cv2.bitwise_or(wide_mask, compact_mask),
    }


def _horizontal_transition_score(gray_crop: np.ndarray) -> float:
    """Score alternating dark<->light character stroke transitions across horizontal scanlines."""
    h, w = gray_crop.shape[:2]
    if h < 8 or w < 15:
        return 0.0
    _, bin_crop = cv2.threshold(gray_crop, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    ys = np.linspace(int(h * 0.2), int(h * 0.8), 5, dtype=int)
    avg_trans = float(np.mean([int(np.count_nonzero(bin_crop[y, 1:] != bin_crop[y, :-1])) for y in ys]))
    if avg_trans < 4.0:
        return 0.0
    if avg_trans <= 14.0:
        return (avg_trans - 4.0) / 10.0
    if avg_trans <= 28.0:
        return 1.0
    return max(0.0, 1.0 - (avg_trans - 28.0) / 30.0)


def _edge_density_score(grad_binary_crop: np.ndarray) -> float:
    """Reward realistic plate character edge density (roughly 12%..55% active gradient pixels)."""
    if grad_binary_crop.size == 0:
        return 0.0
    density = float(np.count_nonzero(grad_binary_crop)) / float(grad_binary_crop.size)
    if density < 0.08:
        return density / 0.08 * 0.3
    if density <= 0.55:
        return 1.0
    return max(0.2, 1.0 - (density - 0.55) / 0.45)


def _score_candidate(
    gray: np.ndarray,
    grad_binary: np.ndarray,
    box: Tuple[int, int, int, int],
    extent: float,
    img_h: int,
) -> Dict[str, float]:
    """Compute an interpretable multi-cue DIP confidence score in [0, 1]."""
    x1, y1, x2, y2 = box
    crop_gray = gray[y1:y2, x1:x2]
    crop_grad = grad_binary[y1:y2, x1:x2]

    trans_score = _horizontal_transition_score(crop_gray)
    edge_score = _edge_density_score(crop_grad)
    extent_score = float(np.clip((extent - 0.30) / 0.55, 0.0, 1.0))

    std_val = float(np.std(crop_gray)) if crop_gray.size > 0 else 0.0
    contrast_score = float(np.clip((std_val - 15.0) / 45.0, 0.0, 1.0))

    cy_ratio = ((y1 + y2) * 0.5) / float(img_h)
    spatial_prior = 0.4 if cy_ratio < 0.12 else 1.0

    total = (
        0.35 * trans_score
        + 0.25 * edge_score
        + 0.20 * contrast_score
        + 0.15 * extent_score
        + 0.05 * spatial_prior
    )
    return {
        "score": round(float(total), 4),
        "trans_score": round(trans_score, 3),
        "edge_score": round(edge_score, 3),
        "contrast_score": round(contrast_score, 3),
        "extent_score": round(extent_score, 3),
    }


def non_max_suppression(
    candidates: List[Dict[str, object]],
    iou_threshold: float = 0.45,
) -> List[Dict[str, object]]:
    """Deduplicate overlapping candidate boxes from wide & compact passes."""
    ranked = sorted(candidates, key=lambda c: c["score"], reverse=True)
    kept: List[Dict[str, object]] = []
    for cand in ranked:
        if all(compute_iou(cand["box_resized"], prev["box_resized"]) < iou_threshold for prev in kept):
            kept.append(cand)
    return kept


def scale_box_to_original(
    box: Tuple[int, int, int, int],
    scale: float,
    orig_w: int,
    orig_h: int,
) -> Tuple[int, int, int, int]:
    """Map a resized bounding box back to original full-resolution pixel coordinates."""
    inv = 1.0 / float(scale)
    x1 = max(0, int(round(box[0] * inv)))
    y1 = max(0, int(round(box[1] * inv)))
    x2 = min(orig_w - 1, int(round(box[2] * inv)))
    y2 = min(orig_h - 1, int(round(box[3] * inv)))
    return (x1, y1, x2, y2)


def crop_plate_with_padding(
    image: np.ndarray,
    box: Tuple[int, int, int, int],
    pad_ratio: float = 0.05,
) -> np.ndarray:
    """Crop the detected plate from the original full-res image with a safety margin."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    px = int(round((x2 - x1) * pad_ratio))
    py = int(round((y2 - y1) * pad_ratio))
    return image[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)].copy()


def localize_plate_classical(
    stage1_results: Dict[str, object],
    include_tophat: bool = False,
    min_aspect_ratio: float = 1.15,
    max_aspect_ratio: float = 6.0,
    min_area_ratio: float = 0.0012,
    max_area_ratio: float = 0.25,
    min_extent: float = 0.35,
    nms_iou: float = 0.45,
    pad_ratio: float = 0.05,
) -> Dict[str, object]:
    """Run complete Stage 2 Classical DIP Plate Localization on Stage 1 outputs."""
    t0 = time.perf_counter()

    orig_img: np.ndarray = stage1_results["original"]
    resized_bgr: np.ndarray = stage1_results["resized"]
    gray: np.ndarray = stage1_results["clahe"]
    scale: float = float(stage1_results["scale"])

    img_h, img_w = gray.shape[:2]
    orig_h, orig_w = orig_img.shape[:2]
    img_area = float(img_h * img_w)

    blackhat = compute_blackhat(gray, kernel_size=(15, 5), include_tophat=include_tophat)
    sobel_x = compute_sobel_x(blackhat)
    otsu_binary, otsu_thresh = threshold_otsu(sobel_x, blur_ksize=(5, 5))
    morph_masks = build_dual_morphology_masks(otsu_binary)

    raw_candidates: List[Dict[str, object]] = []
    pass_specs = [
        ("wide", morph_masks["wide"], max(min_aspect_ratio, 1.8), max_aspect_ratio),
        ("compact", morph_masks["compact"], min_aspect_ratio, min(max_aspect_ratio, 3.6)),
    ]

    for pass_name, mask, ar_min, ar_max in pass_specs:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w < 35 or h < 14 or w > int(0.75 * img_w) or h > int(0.45 * img_h):
                continue

            bbox_area = float(w * h)
            area_ratio = bbox_area / img_area
            if not (min_area_ratio <= area_ratio <= max_area_ratio):
                continue

            aspect_ratio = w / float(h)
            if not (ar_min <= aspect_ratio <= ar_max):
                continue

            extent = float(cv2.contourArea(cnt)) / bbox_area
            if extent < min_extent:
                continue

            box_resized = (x, y, x + w, y + h)
            metrics = _score_candidate(gray, otsu_binary, box_resized, extent, img_h)
            box_orig = scale_box_to_original(box_resized, scale, orig_w, orig_h)

            raw_candidates.append(
                {
                    "pass": pass_name,
                    "box_resized": box_resized,
                    "box_orig": box_orig,
                    "aspect_ratio": round(aspect_ratio, 2),
                    "extent": round(extent, 2),
                    "area_ratio": round(area_ratio, 4),
                    **metrics,
                }
            )

    candidates = non_max_suppression(raw_candidates, iou_threshold=nms_iou)
    best_candidate = candidates[0] if candidates else None
    best_box_orig = best_candidate["box_orig"] if best_candidate else None
    best_crop = (
        crop_plate_with_padding(orig_img, best_box_orig, pad_ratio=pad_ratio)
        if best_box_orig is not None
        else None
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "input_gray": gray,
        "resized_bgr": resized_bgr,
        "blackhat": blackhat,
        "sobel_x": sobel_x,
        "otsu_binary": otsu_binary,
        "otsu_threshold": otsu_thresh,
        "morph_wide": morph_masks["wide"],
        "morph_compact": morph_masks["compact"],
        "morph_combined": morph_masks["combined"],
        "raw_candidate_count": len(raw_candidates),
        "candidates": candidates,
        "best_candidate": best_candidate,
        "best_box_orig": best_box_orig,
        "best_crop": best_crop,
        "runtime_ms": round(elapsed_ms, 2),
    }


def visualize_localization(
    stage1_results: Dict[str, object],
    loc_results: Dict[str, object],
    gt_boxes_orig: Optional[List[Tuple[int, int, int, int]]] = None,
    title_prefix: str = "",
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> None:
    """Plot a 2x4 visual walkthrough of every Stage 2 Classical DIP operation."""
    plt = get_pyplot()
    resized_bgr = loc_results["resized_bgr"]
    orig_bgr = stage1_results["original"]

    cand_vis = resized_bgr.copy()
    for c in loc_results["candidates"][5:]:
        x1, y1, x2, y2 = c["box_resized"]
        cv2.rectangle(cand_vis, (x1, y1), (x2, y2), (0, 220, 220), 1)
    for rank, c in enumerate(loc_results["candidates"][:5], start=1):
        x1, y1, x2, y2 = c["box_resized"]
        cv2.rectangle(cand_vis, (x1, y1), (x2, y2), (255, 140, 0), 2)
        cv2.putText(
            cand_vis,
            f"#{rank}:{c['score']:.2f}",
            (x1, max(14, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 140, 0),
            1,
            cv2.LINE_AA,
        )

    final_vis = orig_bgr.copy()
    best_iou_str = "N/A"
    if gt_boxes_orig:
        for gx1, gy1, gx2, gy2 in gt_boxes_orig:
            cv2.rectangle(final_vis, (gx1, gy1), (gx2, gy2), (0, 220, 0), 3)
    if loc_results["best_box_orig"] is not None:
        px1, py1, px2, py2 = loc_results["best_box_orig"]
        cv2.rectangle(final_vis, (px1, py1), (px2, py2), (0, 0, 255), 3)
        if gt_boxes_orig:
            best_iou = max(compute_iou(loc_results["best_box_orig"], gt) for gt in gt_boxes_orig)
            best_iou_str = f"{best_iou:.2f}"

    crop_rgb = (
        cv2.cvtColor(loc_results["best_crop"], cv2.COLOR_BGR2RGB)
        if loc_results["best_crop"] is not None and loc_results["best_crop"].size > 0
        else None
    )

    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    panels = [
        ("1. Stage 1 CLAHE Grayscale", loc_results["input_gray"], "gray"),
        ("2. Morphological Black-Hat (15x5)", loc_results["blackhat"], "gray"),
        ("3. Sobel Vertical Gradient |Gx|", loc_results["sobel_x"], "gray"),
        (f"4. Otsu Binary (T={loc_results['otsu_threshold']:.0f})", loc_results["otsu_binary"], "gray"),
        ("5. Dual Morph Close (1L + 2L)", loc_results["morph_combined"], "gray"),
        (f"6. Ranked Candidates ({len(loc_results['candidates'])})", cv2.cvtColor(cand_vis, cv2.COLOR_BGR2RGB), None),
        (f"7. Best (Red) vs GT (Green) | IoU={best_iou_str}", cv2.cvtColor(final_vis, cv2.COLOR_BGR2RGB), None),
    ]

    for ax, (title, img, cmap) in zip(axes.flat[:7], panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    ax_crop = axes.flat[7]
    if crop_rgb is not None:
        best_c = loc_results["best_candidate"]
        ax_crop.imshow(crop_rgb)
        ax_crop.set_title(
            f"8. Extracted Crop ({best_c['pass']}, AR={best_c['aspect_ratio']})",
            fontsize=10,
        )
    else:
        ax_crop.text(0.5, 0.5, "No Plate Detected", ha="center", va="center", fontsize=12)
        ax_crop.set_title("8. Extracted Crop", fontsize=10)
    ax_crop.axis("off")

    prefix = f"{title_prefix} — " if title_prefix else ""
    fig.suptitle(
        f"{prefix}Stage 2: Classical DIP Plate Localization ({loc_results['runtime_ms']} ms)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)


def evaluate_classical_localization(
    samples: List[Dict[str, object]],
    limit: Optional[int] = 50,
    iou_threshold: float = 0.5,
    top_k: int = 5,
    random_sample: bool = True,
    seed: int = 42,
) -> Dict[str, object]:
    """Benchmark Stage 2 Classical DIP Localization on an unbiased random sample against GT boxes."""
    records = []
    annotated = [s for s in samples if s["ann_path"] is not None]
    if limit is not None and limit < len(annotated):
        if random_sample:
            eval_samples = random.Random(seed).sample(annotated, limit)
        else:
            eval_samples = annotated[:limit]
    else:
        eval_samples = annotated

    for sample in eval_samples:
        img = load_image(sample["image_path"])
        h, w = img.shape[:2]
        gt_boxes = read_gt_boxes(sample["ann_path"], sample["ann_format"], w, h)
        if not gt_boxes:
            continue

        s1 = preprocess_pipeline(img, denoise_method="bilateral", apply_sharpening=False)
        loc = localize_plate_classical(s1)

        top1_iou = (
            max(compute_iou(loc["best_box_orig"], gt) for gt in gt_boxes)
            if loc["best_box_orig"] is not None
            else 0.0
        )
        topk_iou = max(
            (max(compute_iou(cand["box_orig"], gt) for gt in gt_boxes) for cand in loc["candidates"][:top_k]),
            default=0.0,
        )

        records.append(
            {
                "filename": sample["image_path"].name,
                "image_path": sample["image_path"],
                "gt_boxes": gt_boxes,
                "pred_box": loc["best_box_orig"],
                "num_candidates": len(loc["candidates"]),
                "top1_iou": round(top1_iou, 3),
                "topk_iou": round(topk_iou, 3),
                "hit_top1_05": top1_iou >= iou_threshold,
                "hit_top1_03": top1_iou >= 0.3,
                "hit_topk_05": topk_iou >= iou_threshold,
                "runtime_ms": loc["runtime_ms"],
            }
        )

    total = len(records)
    if total == 0:
        return {"total": 0, "records": []}

    return {
        "total": total,
        "top1_acc_iou50": round(sum(r["hit_top1_05"] for r in records) / total * 100.0, 2),
        "top1_acc_iou30": round(sum(r["hit_top1_03"] for r in records) / total * 100.0, 2),
        f"top{top_k}_recall_iou50": round(sum(r["hit_topk_05"] for r in records) / total * 100.0, 2),
        "mean_top1_iou": round(float(np.mean([r["top1_iou"] for r in records])), 3),
        "mean_topk_iou": round(float(np.mean([r["topk_iou"] for r in records])), 3),
        "avg_runtime_ms": round(float(np.mean([r["runtime_ms"] for r in records])), 2),
        "records": records,
    }
