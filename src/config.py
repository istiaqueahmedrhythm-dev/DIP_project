"""Configuration constants, project directory setup, and shared display helpers."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Dict, Union

if TYPE_CHECKING:
    import pandas as pd

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ANNOTATION_EXTENSIONS = (".xml", ".txt")
IGNORED_TXT_STEMS = {"classes", "readme", "notes", "labels", "_darknet", "data"}

DATASET_CONFIGS = {
    "bengali": {
        "name": "Bangladeshi License Plate Recognition Dataset",
        "author": "Syed Nahin Hossain & Md. Zahim Hassan (KUET)",
        "slug": "syednahinhossain/bangladeshi-license-plate-recognition-dataset",
    },
    "english": {
        "name": "Car License Plate Detection",
        "author": "Andrew Maranhão",
        "slug": "andrewmvd/car-plate-detection",
    },
}


def init_project_dirs(project_root: Union[str, Path] = ".") -> Dict[str, Path]:
    """Create all project directories if missing and return key path handles."""
    root = Path(project_root)
    paths = {
        "root": root,
        "bn_dir": root / "data" / "datasets" / "bengali_plates",
        "bn_images": root / "data" / "datasets" / "bengali_plates" / "images",
        "bn_annotations": root / "data" / "datasets" / "bengali_plates" / "annotations",
        "bn_ocr_dir": root / "data" / "datasets" / "bengali_ocr_crops",
        "bn_ocr_images": root / "data" / "datasets" / "bengali_ocr_crops" / "images",
        "bn_ocr_annotations": root / "data" / "datasets" / "bengali_ocr_crops" / "annotations",
        "en_dir": root / "data" / "datasets" / "english_plates",
        "en_images": root / "data" / "datasets" / "english_plates" / "images",
        "en_annotations": root / "data" / "datasets" / "english_plates" / "annotations",
        "demo_bn": root / "data" / "demo_samples" / "bengali",
        "demo_en": root / "data" / "demo_samples" / "english",
        "cropped_plates": root / "data" / "outputs" / "cropped_plates",
        "stage_viz": root / "data" / "outputs" / "stage_visualizations",
        "labels": root / "data" / "labels",
        "models": root / "models",
        "logs": root / "logs",
    }
    for key, path in paths.items():
        if key != "root":
            path.mkdir(parents=True, exist_ok=True)
    return paths


def get_pyplot():
    """Import matplotlib.pyplot after backend selection."""
    import matplotlib.pyplot as plt

    return plt


def print_table(title: str, df: pd.DataFrame) -> None:
    """Pretty-print a Pandas DataFrame to stdout."""
    print(f"\n--- {title} ---")
    if df.empty:
        print("(empty)")
    else:
        print(df.to_string(index=False))
