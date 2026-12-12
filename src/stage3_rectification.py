"""Stage 3: Geometric rectification (perspective homography, Hough/projection skew, affine deskew)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from src.config import get_pyplot
from src.stage1_preprocess import to_grayscale


def standardize_plate_height(
    plate_bgr: np.ndarray,
    target_height: int = 160,
) -> np.ndarray:
    """Resize a cropped plate to a consistent height while preserving aspect ratio."""
    h, w = plate_bgr.shape[:2]
    if h == target_height or h == 0 or w == 0:
        return plate_bgr.copy()
    scale = target_height / float(h)
    target_width = max(1, int(round(w * scale)))
    interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    return cv2.resize(plate_bgr, (target_width, target_height), interpolation=interp)


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points consistently as (top-left, top-right, bottom-right, bottom-left)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    ordered = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    ordered[0] = pts[np.argmin(s)]  # Top-Left (smallest x + y)
    ordered[2] = pts[np.argmax(s)]  # Bottom-Right (largest x + y)
    ordered[1] = pts[np.argmin(d)]  # Top-Right (smallest y - x)
    ordered[3] = pts[np.argmax(d)]  # Bottom-Left (largest y - x)
    return ordered


def try_perspective_warp(
    plate_bgr: np.ndarray,
    edges: np.ndarray,
    min_area_ratio: float = 0.35,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Attempt 4-corner perspective rectification if a clean convex outer plate quad exists.
    Returns (warped_bgr, ordered_quad) or (None, None) to trigger affine deskew fallback.
    """
    h, w = plate_bgr.shape[:2]
    crop_area = float(h * w)
    closed_edges = cv2.morphologyEx(
        edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    )
    contours, _ = cv2.findContours(closed_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area_ratio * crop_area or area > 0.98 * crop_area:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        quad = order_quad_points(approx)
        tl, tr, br, bl = quad
        top_w = float(np.linalg.norm(tr - tl))
        bot_w = float(np.linalg.norm(br - bl))
        left_h = float(np.linalg.norm(bl - tl))
        right_h = float(np.linalg.norm(br - tr))

        out_w = int(round(max(top_w, bot_w)))
        out_h = int(round(max(left_h, right_h)))
        if out_w < 40 or out_h < 20:
            continue
        if min(top_w, bot_w) < 0.5 * out_w or min(left_h, right_h) < 0.5 * out_h:
            continue
        ar = out_w / float(out_h)
        if not (1.0 <= ar <= 6.5):
            continue

        dst = np.array(
            [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
            dtype=np.float32,
        )
        M = cv2.getPerspectiveTransform(quad, dst)
        warped = cv2.warpPerspective(
            plate_bgr, M, (out_w, out_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        return warped, quad

    return None, None


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Compute weighted median so long horizontal edges dominate short noisy segments."""
    order = np.argsort(values)
    vals = values[order]
    wts = weights[order]
    cum_w = np.cumsum(wts)
    cutoff = 0.5 * float(cum_w[-1])
    idx = int(np.searchsorted(cum_w, cutoff))
    return float(vals[min(idx, len(vals) - 1)])


def estimate_skew_hough(
    edges: np.ndarray,
    max_angle_deg: float = 25.0,
    min_lines: int = 2,
) -> Tuple[Optional[float], List[Tuple[int, int, int, int]]]:
    """
    Estimate plate tilt angle (degrees) via Probabilistic Hough Line Transform.
    Sign convention: positive angle = line slopes down-right (pass directly to getRotationMatrix2D).
    """
    h, w = edges.shape[:2]
    min_len = max(18, int(w * 0.16))
    raw_lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=max(20, int(w * 0.12)),
        minLineLength=min_len,
        maxLineGap=max(6, int(w * 0.05)),
    )
    if raw_lines is None:
        return None, []

    angles: List[float] = []
    weights: List[float] = []
    kept_segments: List[Tuple[int, int, int, int]] = []

    for line in raw_lines:
        x1, y1, x2, y2 = map(int, line[0])
        dx, dy = x2 - x1, y2 - y1
        if dx == 0:
            continue
        if dx < 0:
            dx, dy = -dx, -dy
        angle = float(np.degrees(np.arctan2(dy, dx)))
        if abs(angle) <= max_angle_deg:
            length = float(np.hypot(dx, dy))
            angles.append(angle)
            weights.append(length)
            kept_segments.append((x1, y1, x2, y2))

    if len(angles) < min_lines:
        return None, kept_segments

    est_angle = _weighted_median(np.array(angles, dtype=np.float32), np.array(weights, dtype=np.float32))
    return est_angle, kept_segments


def rotate_plate_affine(
    image: np.ndarray,
    angle_deg: float,
    border_mode: int = cv2.BORDER_REPLICATE,
    expand_canvas: bool = True,
) -> np.ndarray:
    """
    Rotate plate via Affine Transformation (`cv2.getRotationMatrix2D` + `cv2.warpAffine`).
    Uses BORDER_REPLICATE so no harsh black corner triangles confuse Stage 4 binarization.
    """
    h, w = image.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)

    if expand_canvas:
        cos_a = abs(M[0, 0])
        sin_a = abs(M[0, 1])
        new_w = int(round(h * sin_a + w * cos_a))
        new_h = int(round(h * cos_a + w * sin_a))
        M[0, 2] += (new_w / 2.0) - cx
        M[1, 2] += (new_h / 2.0) - cy
    else:
        new_w, new_h = w, h

    return cv2.warpAffine(
        image,
        M,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=border_mode,
    )


def estimate_skew_projection(
    gray: np.ndarray,
    angle_range: float = 15.0,
    step_deg: float = 1.0,
) -> float:
    """
    Fallback skew estimator: sweeps candidate deskew angles and picks the angle
    maximizing horizontal projection profile variance (sharp text rows vs. blank gaps).
    """
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    best_angle = 0.0
    best_var = -1.0

    for theta in np.arange(-angle_range, angle_range + 1e-6, step_deg):
        rot = rotate_plate_affine(binary, float(theta), border_mode=cv2.BORDER_CONSTANT, expand_canvas=False)
        row_profile = np.sum(rot > 0, axis=1, dtype=np.float32)
        var_score = float(np.var(row_profile))
        if var_score > best_var:
            best_var = var_score
            best_angle = float(theta)

    return best_angle


def rectify_plate(
    plate_bgr: np.ndarray,
    target_height: int = 160,
    try_perspective: bool = True,
    min_deskew_angle: float = 0.8,
    max_angle_deg: float = 25.0,
) -> Dict[str, object]:
    """
    Run full Stage 3 Geometric Rectification on a cropped license plate:
    1. Standardize height
    2. Compute bilateral-denoised grayscale + Canny edges
    3. Try 4-corner perspective homography (Method A)
    4. Fallback to Hough-line skew (Method B1) -> Projection variance skew (Method B2) + Affine deskew
    """
    standardized = standardize_plate_height(plate_bgr, target_height=target_height)
    gray = to_grayscale(standardized)
    smooth = cv2.bilateralFilter(gray, 7, 50, 50)
    edges = cv2.Canny(smooth, 50, 150)

    # Method A: 4-corner perspective warp
    quad = None
    if try_perspective:
        warped, quad = try_perspective_warp(standardized, edges)
        if warped is not None:
            rectified = standardize_plate_height(warped, target_height=target_height)
            return {
                "raw_crop": plate_bgr,
                "standardized": standardized,
                "edges": edges,
                "method": "perspective_4pt",
                "quad": quad,
                "hough_lines": [],
                "estimated_angle_deg": 0.0,
                "applied_rotation": True,
                "rectified": rectified,
            }

    # Method B1: Length-weighted Hough line skew
    angle_deg, hough_lines = estimate_skew_hough(edges, max_angle_deg=max_angle_deg)
    if angle_deg is not None:
        method = "hough_affine"
    else:
        # Method B2: Horizontal projection variance sweep
        angle_deg = estimate_skew_projection(smooth, angle_range=min(15.0, max_angle_deg), step_deg=1.0)
        method = "projection_affine"

    applied = abs(angle_deg) >= min_deskew_angle
    if applied:
        rotated = rotate_plate_affine(standardized, angle_deg, border_mode=cv2.BORDER_REPLICATE, expand_canvas=True)
        rectified = standardize_plate_height(rotated, target_height=target_height)
    else:
        rectified = standardized.copy()

    return {
        "raw_crop": plate_bgr,
        "standardized": standardized,
        "edges": edges,
        "method": method,
        "quad": None,
        "hough_lines": hough_lines,
        "estimated_angle_deg": round(float(angle_deg), 2),
        "applied_rotation": applied,
        "rectified": rectified,
    }


def visualize_rectification(
    rect_results: Dict[str, object],
    title_prefix: str = "",
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> None:
    """Plot a 1x4 figure: Raw Crop -> Canny Edges -> Geometry Overlay -> Rectified Plate."""
    plt = get_pyplot()
    std_bgr = rect_results["standardized"]
    overlay = std_bgr.copy()

    if rect_results["quad"] is not None:
        pts = rect_results["quad"].astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(overlay, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
        for x, y in rect_results["quad"].astype(np.int32):
            cv2.circle(overlay, (int(x), int(y)), 5, (0, 0, 255), -1)
        overlay_title = "3. Detected 4-Corner Quad"
    elif rect_results["hough_lines"]:
        for x1, y1, x2, y2 in rect_results["hough_lines"]:
            cv2.line(overlay, (x1, y1), (x2, y2), (0, 220, 0), 2)
        overlay_title = f"3. Hough Lines (θ={rect_results['estimated_angle_deg']:+.2f}°)"
    else:
        overlay_title = f"3. Projection Sweep (θ={rect_results['estimated_angle_deg']:+.2f}°)"

    panels = [
        ("1. Standardized Plate Crop", cv2.cvtColor(std_bgr, cv2.COLOR_BGR2RGB), None),
        ("2. Canny Edge Map", rect_results["edges"], "gray"),
        (overlay_title, cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), None),
        (
            f"4. Rectified ({rect_results['method']})",
            cv2.cvtColor(rect_results["rectified"], cv2.COLOR_BGR2RGB),
            None,
        ),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for ax, (title, img, cmap) in zip(axes, panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    prefix = f"{title_prefix} — " if title_prefix else ""
    fig.suptitle(
        f"{prefix}Stage 3: Geometric Rectification (Angle={rect_results['estimated_angle_deg']:+.2f}°, "
        f"Rotated={rect_results['applied_rotation']})",
        fontsize=12,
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
