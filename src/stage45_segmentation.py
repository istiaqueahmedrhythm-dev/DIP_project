"""Stages 4-5: Polarity detection, shadow removal, binarization, CC cleaning & segmentation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from skimage.filters import threshold_sauvola

from src.config import get_pyplot
from src.stage1_preprocess import to_grayscale


def detect_plate_polarity(gray: np.ndarray) -> Tuple[np.ndarray, str]:
    """
    Detect whether the plate has dark text on a light background or light text on a dark background.
    If light-on-dark is detected, invert grayscale (255 - gray) so all downstream Stage 4 steps
    uniformly process dark characters on a bright background.
    """
    h, w = gray.shape[:2]
    mh, mw = max(2, int(0.12 * h)), max(2, int(0.12 * w))
    border_pixels = np.concatenate(
        [gray[:mh, :].ravel(), gray[h - mh:, :].ravel(), gray[:, :mw].ravel(), gray[:, w - mw:].ravel()]
    )
    border_med = float(np.median(border_pixels))
    _, otsu_fg = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    bright_ratio = float(np.count_nonzero(otsu_fg)) / float(max(otsu_fg.size, 1))

    if border_med < 110.0 and 0.08 <= bright_ratio <= 0.45:
        return (255 - gray), "light_on_dark"
    return gray.copy(), "dark_on_light"


def normalize_illumination(
    gray: np.ndarray,
    bg_kernel_size: int = 31,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Flatten uneven shadows across a plate using Morphological Background Division:
        bg = MorphologicalClosing(gray, ellipse)
        norm = clip((gray / (bg + 1)) * 255, 0, 255)
    Returns (normalized_gray, estimated_background).
    """
    smooth = cv2.bilateralFilter(gray, 5, 40, 40)
    k = bg_kernel_size if bg_kernel_size % 2 == 1 else bg_kernel_size + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(smooth, cv2.MORPH_CLOSE, kernel)
    norm = np.clip((smooth.astype(np.float32) / (bg.astype(np.float32) + 1.0)) * 255.0, 0, 255).astype(np.uint8)
    norm = cv2.normalize(norm, None, 0, 255, cv2.NORM_MINMAX)
    return norm, bg


def binarize_plate(
    norm_gray: np.ndarray,
    sauvola_k: float = 0.15,
    adaptive_c: int = 10,
) -> Dict[str, np.ndarray]:
    """
    Compute three inverted binary maps (white text = 255, black background = 0):
    - 'otsu':     Global Otsu threshold
    - 'adaptive': Local Adaptive Gaussian threshold
    - 'sauvola':  Local Sauvola threshold (wider window prevents stroke hollowing at 160px height)
    """
    h, w = norm_gray.shape[:2]
    win = min(51, max(25, (min(h, w) // 2) | 1))
    if win >= min(h, w):
        win = max(7, (min(h, w) - 1) | 1)
    if win % 2 == 0:
        win += 1

    _, otsu_bin = cv2.threshold(norm_gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    adaptive_bin = cv2.adaptiveThreshold(
        norm_gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        win,
        adaptive_c,
    )
    sauvola_thresh = threshold_sauvola(norm_gray, window_size=win, k=sauvola_k)
    sauvola_bin = ((norm_gray < sauvola_thresh).astype(np.uint8)) * 255

    return {
        "otsu": otsu_bin,
        "adaptive": adaptive_bin,
        "sauvola": sauvola_bin,
    }


def clean_plate_binary(binary: np.ndarray) -> np.ndarray:
    """
    Remove outer plate frames, corner bolts, and microscopic specks via Connected Component
    Labeling while preserving small interior Bengali vowel marks, dots, and hyphens.
    """
    h, w = binary.shape[:2]
    plate_area = float(h * w)
    work = binary.copy()

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(work, connectivity=8)
    cleaned = np.zeros_like(work)

    # Gentler interior thresholds so Bengali diacritics/dots/hyphens survive
    min_interior_area = max(6, int(0.0005 * plate_area))
    min_interior_h = max(4, int(0.04 * h))

    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])

        # Drop full-width horizontal border bars or full-height frame edges
        if cw > int(0.78 * w) or ch > int(0.88 * h):
            continue

        touches_border = (x <= 1) or (y <= 1) or (x + cw >= w - 1) or (y + ch >= h - 1)
        ar = cw / float(max(ch, 1))
        if touches_border:
            if ar > 4.0 or ar < 0.22 or area < int(0.006 * plate_area):
                continue
        else:
            if area < min_interior_area or ch < min_interior_h:
                continue

        cleaned[labels == lbl] = 255

    return cleaned


def segment_lines_horizontal(clean_binary: np.ndarray) -> Dict[str, object]:
    """
    Analyze Horizontal Projection Profile H(y) to automatically classify:
    - '2-line' (typical Bangladeshi Bangla plate: top metro line + bottom digits)
    - '1-line' (typical English alphanumeric plate)
    """
    h, w = clean_binary.shape[:2]
    raw_profile = np.sum(clean_binary > 0, axis=1, dtype=np.float32)
    kernel = np.ones(5, dtype=np.float32) / 5.0
    smooth_profile = np.convolve(raw_profile, kernel, mode="same")
    max_val = float(np.max(smooth_profile)) if smooth_profile.size > 0 else 0.0

    if max_val < 1.0:
        return {
            "layout": "1-line",
            "h_profile": smooth_profile,
            "split_row": None,
            "line_bounds": [(0, h)],
            "line_images": [clean_binary.copy()],
        }

    active_rows = np.where(smooth_profile > 0.08 * max_val)[0]
    y_top = int(active_rows[0]) if len(active_rows) > 0 else 0
    y_bot = int(active_rows[-1]) + 1 if len(active_rows) > 0 else h
    active_h = y_bot - y_top

    split_row = None
    if active_h >= 30:
        mid_start = y_top + int(0.28 * active_h)
        mid_end = y_top + int(0.72 * active_h)
        if mid_end > mid_start + 2:
            valley_rel = int(np.argmin(smooth_profile[mid_start:mid_end]))
            y_valley = mid_start + valley_rel
            valley_val = float(smooth_profile[y_valley])
            top_peak = float(np.max(smooth_profile[y_top:y_valley])) if y_valley > y_top else 0.0
            bot_peak = float(np.max(smooth_profile[y_valley + 1:y_bot])) if y_bot > y_valley + 1 else 0.0

            if (
                valley_val < 0.28 * max_val
                and top_peak >= 0.35 * max_val
                and bot_peak >= 0.35 * max_val
                and (y_valley - y_top) >= 0.18 * active_h
                and (y_bot - y_valley) >= 0.18 * active_h
            ):
                split_row = y_valley

    def _tight_strip(r1: int, r2: int) -> Tuple[int, int, np.ndarray]:
        sub_prof = raw_profile[r1:r2]
        nz = np.where(sub_prof > 0)[0]
        if len(nz) > 0:
            nr1 = max(r1, r1 + int(nz[0]) - 2)
            nr2 = min(r2, r1 + int(nz[-1]) + 3)
        else:
            nr1, nr2 = r1, r2
        return nr1, nr2, clean_binary[nr1:nr2, :].copy()

    if split_row is not None:
        layout = "2-line"
        t1, t2, img1 = _tight_strip(y_top, split_row)
        b1, b2, img2 = _tight_strip(split_row, y_bot)
        line_bounds = [(t1, t2), (b1, b2)]
        line_images = [img1, img2]
    else:
        layout = "1-line"
        t1, t2, img1 = _tight_strip(y_top, y_bot)
        line_bounds = [(t1, t2)]
        line_images = [img1]

    return {
        "layout": layout,
        "h_profile": smooth_profile,
        "split_row": split_row,
        "line_bounds": line_bounds,
        "line_images": line_images,
    }


def detect_matra_row(line_binary: np.ndarray) -> Tuple[Optional[int], float]:
    """
    Detect the Bengali Matra (top horizontal headline bar connecting letters) in the
    upper 45% of a text line via row-wise foreground density.
    Returns (matra_row_index or None, peak_density).
    """
    lh, lw = line_binary.shape[:2]
    if lh < 12 or lw < 20:
        return None, 0.0
    row_density = np.sum(line_binary > 0, axis=1, dtype=np.float32) / float(lw)
    top_band = max(4, int(0.45 * lh))
    idx = int(np.argmax(row_density[:top_band]))
    peak = float(row_density[idx])
    mean_d = float(np.mean(row_density)) + 1e-6
    if peak >= 0.30 and peak >= 1.35 * mean_d:
        return idx, round(peak, 3)
    return None, round(peak, 3)


def segment_tokens_from_line(
    line_binary: np.ndarray,
    mode: str = "char",
) -> Dict[str, object]:
    """
    Segment a single line strip into sorted left-to-right boxes + crops.
    - mode='char': individual English letters/digits or Bengali bottom-line digits.
    - mode='word': merges closely spaced glyphs so Matra-connected Bengali words stay intact.
    """
    lh, lw = line_binary.shape[:2]
    v_profile = np.sum(line_binary > 0, axis=0, dtype=np.float32)
    if lh < 8 or lw < 10:
        return {"mode": mode, "v_profile": v_profile, "boxes": [], "crops": []}

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(line_binary, connectivity=8)
    raw_boxes: List[List[int]] = []
    min_area = max(6, int(0.001 * lh * lw))
    min_h = max(4, int(0.10 * lh))

    for lbl in range(1, num_labels):
        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        cw = int(stats[lbl, cv2.CC_STAT_WIDTH])
        ch = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area or ch < min_h or cw < 3:
            continue
        raw_boxes.append([x, y, x + cw, y + ch])

    raw_boxes.sort(key=lambda b: b[0])
    merged: List[List[int]] = []
    word_gap = max(6, int(0.14 * lh))

    for box in raw_boxes:
        if not merged:
            merged.append(box)
            continue
        prev = merged[-1]
        horiz_overlap = min(prev[2], box[2]) - max(prev[0], box[0])
        min_w = float(min(prev[2] - prev[0], box[2] - box[0]))
        gap = box[0] - prev[2]

        should_merge = (
            (mode == "char" and horiz_overlap >= 0.40 * min_w)
            or (mode == "word" and gap <= word_gap)
        )
        if should_merge:
            prev[0] = min(prev[0], box[0])
            prev[1] = min(prev[1], box[1])
            prev[2] = max(prev[2], box[2])
            prev[3] = max(prev[3], box[3])
        else:
            merged.append(box)

    boxes = [tuple(b) for b in merged]
    crops = [line_binary[y1:y2, x1:x2].copy() for (x1, y1, x2, y2) in boxes]
    return {
        "mode": mode,
        "v_profile": v_profile,
        "boxes": boxes,
        "crops": crops,
    }


def segment_plate_pipeline(
    rectified_bgr: np.ndarray,
    binarize_method: str = "sauvola",
) -> Dict[str, object]:
    """
    Run full Stages 4-5 DIP Pipeline on a rectified plate crop:
    Grayscale -> Polarity -> Shadow Removal -> Multi-Method Binarization -> CC Cleaning
    -> Horizontal Projection (1-line vs 2-line) -> Matra Detection -> Vertical Token Segmentation.
    """
    gray_raw = to_grayscale(rectified_bgr)
    gray, polarity = detect_plate_polarity(gray_raw)
    norm_gray, bg_est = normalize_illumination(gray, bg_kernel_size=31)
    bins = binarize_plate(norm_gray)

    chosen_raw = bins.get(binarize_method.lower(), bins["sauvola"])
    clean_bin = clean_plate_binary(chosen_raw)

    line_info = segment_lines_horizontal(clean_bin)
    layout = line_info["layout"]

    line_segments = []
    matra_row_global = None
    matra_density = 0.0

    for idx, (line_img, (y1, y2)) in enumerate(zip(line_info["line_images"], line_info["line_bounds"])):
        mode = "word" if (layout == "2-line" and idx == 0) else "char"
        seg = segment_tokens_from_line(line_img, mode=mode)
        matra_local = None
        if layout == "2-line" and idx == 0:
            matra_local, matra_density = detect_matra_row(line_img)
            if matra_local is not None:
                matra_row_global = y1 + matra_local

        line_segments.append(
            {
                "line_index": idx,
                "y_bounds": (y1, y2),
                "line_binary": line_img,
                "matra_row_local": matra_local,
                **seg,
            }
        )

    return {
        "rectified_bgr": rectified_bgr,
        "gray": gray,
        "polarity": polarity,
        "background": bg_est,
        "normalized": norm_gray,
        "bin_otsu": bins["otsu"],
        "bin_adaptive": bins["adaptive"],
        "bin_sauvola": bins["sauvola"],
        "binarize_method": binarize_method,
        "clean_binary": clean_bin,
        "layout": layout,
        "h_profile": line_info["h_profile"],
        "split_row": line_info["split_row"],
        "matra_row_global": matra_row_global,
        "matra_density": matra_density,
        "lines": line_segments,
    }


def visualize_binarization_comparison(
    seg_results: Dict[str, object],
    title_prefix: str = "",
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> None:
    """Plot Stage 4 comparison: Gray -> Shadow-Normalized -> Otsu -> Adaptive -> Sauvola Cleaned."""
    plt = get_pyplot()
    panels = [
        ("1. Rectified Gray", seg_results["gray"]),
        ("2. Shadow Normalized", seg_results["normalized"]),
        ("3. Otsu Global", seg_results["bin_otsu"]),
        ("4. Adaptive Gaussian", seg_results["bin_adaptive"]),
        (f"5. {seg_results['binarize_method'].title()} + CC Cleaned", seg_results["clean_binary"]),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(18, 3.6))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img, cmap="gray")
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    prefix = f"{title_prefix} — " if title_prefix else ""
    fig.suptitle(f"{prefix}Stage 4: Illumination Normalization & Binarization Comparison", fontsize=12, fontweight="bold")
    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)


def visualize_segmentation(
    seg_results: Dict[str, object],
    title_prefix: str = "",
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> None:
    """Plot Stage 5 Horizontal/Vertical Projection Profiles, Matra marker & Segmented Tokens."""
    plt = get_pyplot()
    clean_bin = seg_results["clean_binary"]
    h_prof = seg_results["h_profile"]
    lines = seg_results["lines"]
    h, w = clean_bin.shape[:2]

    n_lines = len(lines)
    fig = plt.figure(figsize=(15, 4.2 + 2.8 * n_lines))
    gs = fig.add_gridspec(1 + n_lines, 2, width_ratios=[2.2, 1.0], hspace=0.45, wspace=0.22)

    ax_plate = fig.add_subplot(gs[0, 0])
    plate_rgb = cv2.cvtColor(clean_bin, cv2.COLOR_GRAY2RGB)
    if seg_results["split_row"] is not None:
        cv2.line(plate_rgb, (0, seg_results["split_row"]), (w - 1, seg_results["split_row"]), (255, 50, 50), 2)
    if seg_results["matra_row_global"] is not None:
        cv2.line(plate_rgb, (0, seg_results["matra_row_global"]), (w - 1, seg_results["matra_row_global"]), (0, 220, 255), 2)
    ax_plate.imshow(plate_rgb)
    matra_note = f" | Matra row={seg_results['matra_row_global']}" if seg_results["matra_row_global"] is not None else ""
    ax_plate.set_title(f"Cleaned Plate — Detected Layout: {seg_results['layout'].upper()}{matra_note}", fontsize=11)
    ax_plate.axis("off")

    ax_hprof = fig.add_subplot(gs[0, 1])
    ys = np.arange(len(h_prof))
    ax_hprof.plot(h_prof, ys, color="steelblue", lw=1.8)
    ax_hprof.fill_betweenx(ys, 0, h_prof, color="steelblue", alpha=0.25)
    ax_hprof.invert_yaxis()
    if seg_results["split_row"] is not None:
        ax_hprof.axhline(seg_results["split_row"], color="red", ls="--", lw=1.5, label="Line Split Valley")
    if seg_results["matra_row_global"] is not None:
        ax_hprof.axhline(seg_results["matra_row_global"], color="darkturquoise", ls=":", lw=1.5, label="Matra Peak")
    ax_hprof.set_title("Horizontal Projection H(y)", fontsize=10)
    ax_hprof.set_xlabel("Foreground Pixels")
    ax_hprof.set_ylabel("Row y")
    if seg_results["split_row"] is not None or seg_results["matra_row_global"] is not None:
        ax_hprof.legend(loc="lower right", fontsize=8)

    for i, line_seg in enumerate(lines):
        line_rgb = cv2.cvtColor(line_seg["line_binary"], cv2.COLOR_GRAY2RGB)
        for idx_t, (x1, y1, x2, y2) in enumerate(line_seg["boxes"], start=1):
            color = (0, 220, 120) if line_seg["mode"] == "char" else (255, 180, 0)
            cv2.rectangle(line_rgb, (x1, y1), (x2, y2), color, 2)
            cv2.putText(line_rgb, str(idx_t), (x1, max(12, y1 + 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        ax_line = fig.add_subplot(gs[1 + i, 0])
        ax_line.imshow(line_rgb)
        ax_line.set_title(
            f"Line {i + 1} ({line_seg['mode'].upper()} segmentation) — {len(line_seg['boxes'])} tokens",
            fontsize=10,
        )
        ax_line.axis("off")

        ax_vprof = fig.add_subplot(gs[1 + i, 1])
        xs = np.arange(len(line_seg["v_profile"]))
        ax_vprof.plot(xs, line_seg["v_profile"], color="darkorange", lw=1.3)
        ax_vprof.fill_between(xs, 0, line_seg["v_profile"], color="darkorange", alpha=0.25)
        ax_vprof.set_title(f"Line {i + 1} Vertical Projection V(x)", fontsize=10)
        ax_vprof.set_xlabel("Column x")
        ax_vprof.set_ylabel("Fg Pixels")

    prefix = f"{title_prefix} — " if title_prefix else ""
    fig.suptitle(f"{prefix}Stage 5: Projection Profiles & Script-Aware Segmentation", fontsize=13, fontweight="bold")

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)
