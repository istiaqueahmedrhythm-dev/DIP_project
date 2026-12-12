"""Stage 1: Spatial-domain DIP pre-processing functions and visualizations."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import cv2
import numpy as np

from src.config import get_pyplot


def resize_keep_aspect(
    image: np.ndarray,
    target_width: int = 800,
) -> Tuple[np.ndarray, float]:
    """Resize image to target_width while preserving aspect ratio."""
    h, w = image.shape[:2]
    if w == target_width:
        return image.copy(), 1.0
    scale = target_width / float(w)
    target_height = int(round(h * scale))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(image, (target_width, target_height), interpolation=interp)
    return resized, scale


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR image to single-channel grayscale."""
    if image.ndim == 2:
        return image.copy()
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def gamma_correction(image: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Apply power-law (gamma) transform using a 256-entry LUT."""
    if gamma <= 0:
        raise ValueError("gamma must be > 0")
    if abs(gamma - 1.0) < 1e-3:
        return image.copy()
    inv_gamma = 1.0 / gamma
    lut = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(image, lut)


def auto_gamma_value(gray: np.ndarray, target_mean: float = 128.0) -> float:
    """Estimate a gentle gamma value based on mean image intensity."""
    mean_val = float(np.mean(gray))
    if mean_val < 1.0 or mean_val > 254.0:
        return 1.0
    gamma = np.log(mean_val / 255.0) / np.log(target_mean / 255.0)
    return float(np.clip(gamma, 0.5, 2.2))


def denoise(
    gray: np.ndarray,
    method: str = "bilateral",
    ksize: int = 5,
    bilateral_d: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> np.ndarray:
    """Apply spatial noise filtering: 'bilateral', 'gaussian', or 'median'."""
    method = method.lower()
    if method == "bilateral":
        return cv2.bilateralFilter(gray, bilateral_d, sigma_color, sigma_space)
    if method == "gaussian":
        k = ksize if ksize % 2 == 1 else ksize + 1
        return cv2.GaussianBlur(gray, (k, k), 0)
    if method == "median":
        k = ksize if ksize % 2 == 1 else ksize + 1
        return cv2.medianBlur(gray, k)
    raise ValueError(f"Unknown denoise method '{method}'. Choose bilateral, gaussian, or median.")


def enhance_contrast_clahe(
    gray: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def unsharp_mask(
    gray: np.ndarray,
    sigma: float = 1.0,
    strength: float = 1.2,
) -> np.ndarray:
    """Sharpen character edges using Unsharp Masking."""
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma)
    return cv2.addWeighted(gray, 1.0 + strength, blurred, -strength, 0)


def compute_sharpness(gray: np.ndarray) -> float:
    """Estimate sharpness via variance of the Laplacian (higher = sharper)."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def preprocess_pipeline(
    image: np.ndarray,
    target_width: int = 800,
    use_auto_gamma: bool = True,
    gamma: Optional[float] = None,
    denoise_method: str = "bilateral",
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid: Tuple[int, int] = (8, 8),
    apply_sharpening: bool = False,
) -> Dict[str, object]:
    """Run full Stage 1 DIP pre-processing and return every intermediate image."""
    resized, scale = resize_keep_aspect(image, target_width=target_width)
    gray = to_grayscale(resized)

    if gamma is not None:
        used_gamma = gamma
    elif use_auto_gamma:
        used_gamma = auto_gamma_value(gray)
    else:
        used_gamma = 1.0
    gamma_img = gamma_correction(gray, gamma=used_gamma)

    denoised = denoise(gamma_img, method=denoise_method)
    clahe_img = enhance_contrast_clahe(
        denoised,
        clip_limit=clahe_clip_limit,
        tile_grid_size=clahe_tile_grid,
    )
    final_img = unsharp_mask(clahe_img) if apply_sharpening else clahe_img

    return {
        "original": image,
        "resized": resized,
        "grayscale": gray,
        "gamma": gamma_img,
        "denoised": denoised,
        "clahe": clahe_img,
        "output": final_img,
        "scale": scale,
        "used_gamma": round(used_gamma, 3),
        "sharpness_before": round(compute_sharpness(gray), 2),
        "sharpness_after": round(compute_sharpness(final_img), 2),
    }


def visualize_preprocessing(
    results: Dict[str, object],
    title_prefix: str = "",
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> None:
    """Plot all 6 Stage 1 DIP steps in a 2x3 matplotlib grid."""
    plt = get_pyplot()
    resized_rgb = cv2.cvtColor(results["resized"], cv2.COLOR_BGR2RGB)
    stages = [
        ("1. Resized Input", resized_rgb, None),
        ("2. Grayscale", results["grayscale"], "gray"),
        (f"3. Auto-Gamma (γ={results['used_gamma']})", results["gamma"], "gray"),
        ("4. Denoised (Bilateral)", results["denoised"], "gray"),
        ("5. CLAHE Enhanced", results["clahe"], "gray"),
        ("6. Final Output (Unsharp)", results["output"], "gray"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (title, img, cmap) in zip(axes.flat, stages):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    prefix = f"{title_prefix} — " if title_prefix else ""
    fig.suptitle(
        f"{prefix}Stage 1: DIP Pre-processing "
        f"(Sharpness: {results['sharpness_before']} → {results['sharpness_after']})",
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


def compare_denoise_filters(
    gray: np.ndarray,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> None:
    """Visual comparison: Gaussian vs. Median vs. Bilateral spatial filtering."""
    plt = get_pyplot()
    gaussian_img = denoise(gray, method="gaussian", ksize=5)
    median_img = denoise(gray, method="median", ksize=5)
    bilateral_img = denoise(gray, method="bilateral")

    panels = [
        ("Original Grayscale", gray),
        (f"Gaussian 5x5 (Sharp: {compute_sharpness(gaussian_img):.1f})", gaussian_img),
        (f"Median 5x5 (Sharp: {compute_sharpness(median_img):.1f})", median_img),
        (f"Bilateral (Sharp: {compute_sharpness(bilateral_img):.1f})", bilateral_img),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img, cmap="gray")
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    fig.suptitle("DIP Comparison: Spatial Denoising Filters (Edge Preservation)", fontsize=12, fontweight="bold")
    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)


def compare_histogram_equalization(
    gray: np.ndarray,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> None:
    """Visual comparison: Raw Grayscale vs. Global HE vs. CLAHE with intensity histograms."""
    plt = get_pyplot()
    global_he = cv2.equalizeHist(gray)
    clahe_img = enhance_contrast_clahe(gray, clip_limit=2.0, tile_grid_size=(8, 8))

    items = [
        ("Original Grayscale", gray),
        ("Global Histogram Equalization", global_he),
        ("CLAHE (clip=2.0, 8x8)", clahe_img),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for col, (title, img) in enumerate(items):
        axes[0, col].imshow(img, cmap="gray")
        axes[0, col].set_title(title, fontsize=11)
        axes[0, col].axis("off")

        axes[1, col].hist(img.ravel(), bins=256, range=(0, 256), color="steelblue")
        axes[1, col].set_title(f"Histogram — {title}", fontsize=9)
        axes[1, col].set_xlim(0, 255)
        axes[1, col].set_xlabel("Intensity")
        axes[1, col].set_ylabel("Pixel Count")

    fig.suptitle("DIP Comparison: Global Histogram Equalization vs. CLAHE", fontsize=12, fontweight="bold")
    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)
