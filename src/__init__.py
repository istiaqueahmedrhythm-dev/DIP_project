"""Modular bilingual (Bangladeshi Bangla & English) DIP license plate detection package."""

from __future__ import annotations

import importlib
from typing import Dict, Tuple

_EXPORTS: Dict[str, Tuple[str, str]] = {
    "DATASET_CONFIGS": ("src.config", "DATASET_CONFIGS"),
    "init_project_dirs": ("src.config", "init_project_dirs"),
    "compute_iou": ("src.data_io", "compute_iou"),
    "download_and_organize_datasets": ("src.data_io", "download_and_organize_datasets"),
    "draw_gt_boxes": ("src.data_io", "draw_gt_boxes"),
    "load_dataset_entries": ("src.data_io", "load_dataset_entries"),
    "load_filtered_datasets": ("src.data_io", "load_filtered_datasets"),
    "load_image": ("src.data_io", "load_image"),
    "pick_sample": ("src.data_io", "pick_sample"),
    "read_gt_boxes": ("src.data_io", "read_gt_boxes"),
    "save_image": ("src.data_io", "save_image"),
    "prepare_yolo_dataset": ("src.prepare_yolo_dataset", "prepare_yolo_dataset"),
    "compute_sharpness": ("src.stage1_preprocess", "compute_sharpness"),
    "preprocess_pipeline": ("src.stage1_preprocess", "preprocess_pipeline"),
    "crop_plate_with_padding": ("src.stage2_localization", "crop_plate_with_padding"),
    "evaluate_classical_localization": ("src.stage2_localization", "evaluate_classical_localization"),
    "localize_plate_classical": ("src.stage2_localization", "localize_plate_classical"),
    "rectify_plate": ("src.stage3_rectification", "rectify_plate"),
    "rotate_plate_affine": ("src.stage3_rectification", "rotate_plate_affine"),
    "segment_plate_pipeline": ("src.stage45_segmentation", "segment_plate_pipeline"),
    "PlateLogger": ("src.stage6_ocr_logger", "PlateLogger"),
    "get_surya_predictors": ("src.stage6_ocr_logger", "get_surya_predictors"),
    "recognize_plate": ("src.stage6_ocr_logger", "recognize_plate"),
    "run_full_dip_pipeline": ("src.stage6_ocr_logger", "run_full_dip_pipeline"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str):
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
