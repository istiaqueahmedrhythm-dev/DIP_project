"""Modular bilingual (Bangladeshi Bangla & English) DIP license plate detection package."""

from src.config import DATASET_CONFIGS, init_project_dirs
from src.data_io import (
    compute_iou,
    download_and_organize_datasets,
    draw_gt_boxes,
    load_dataset_entries,
    load_filtered_datasets,
    load_image,
    pick_sample,
    read_gt_boxes,
    save_image,
)
from src.stage1_preprocess import compute_sharpness, preprocess_pipeline
from src.stage2_localization import (
    crop_plate_with_padding,
    evaluate_classical_localization,
    localize_plate_classical,
)
from src.stage3_rectification import rectify_plate, rotate_plate_affine
from src.stage45_segmentation import segment_plate_pipeline
from src.stage6_ocr_logger import (
    PlateLogger,
    get_surya_predictors,
    recognize_plate,
    run_full_dip_pipeline,
)

__all__ = [
    "DATASET_CONFIGS",
    "PlateLogger",
    "compute_iou",
    "compute_sharpness",
    "crop_plate_with_padding",
    "download_and_organize_datasets",
    "draw_gt_boxes",
    "evaluate_classical_localization",
    "get_surya_predictors",
    "init_project_dirs",
    "load_dataset_entries",
    "load_filtered_datasets",
    "load_image",
    "localize_plate_classical",
    "pick_sample",
    "preprocess_pipeline",
    "read_gt_boxes",
    "recognize_plate",
    "rectify_plate",
    "rotate_plate_affine",
    "run_full_dip_pipeline",
    "save_image",
    "segment_plate_pipeline",
]
