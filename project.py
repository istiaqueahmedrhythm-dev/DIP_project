#!/usr/bin/env python3
"""
CLI Entrypoint: Bilingual English & Bengali License Plate Detector, DIP Pipeline & Logger.

Modularized standalone Python version of `project.ipynb`.
Core implementation lives in `src/`:
    - src/config.py                : Constants, directory setup, plotting & table helpers
    - src/data_io.py               : Kaggle ingestion, Unicode image I/O, VOC/YOLO GT parser, filtering
    - src/stage1_preprocess.py     : Stage 1 spatial pre-processing (resize, gamma LUT, denoise, CLAHE, unsharp)
    - src/stage2_localization.py   : Stage 2 classical DIP localization (Black-Hat, Sobel |Gx|, dual morph, NMS, IoU)
    - src/stage3_rectification.py  : Stage 3 geometric rectification (4-corner homography, Hough/projection deskew)
    - src/stage45_segmentation.py  : Stages 4-5 polarity, shadow removal, Sauvola, CC cleaning, projection & Matra
    - src/stage6_ocr_logger.py     : Stage 6 Surya OCR, text cleanup, PlateLogger & run_full_dip_pipeline
    - src/runners.py               : Walkthrough, benchmark, synthetic tilt validation & end-to-end demo runners

Usage examples:
    python project.py
    python project.py --bn-idx 12 --en-idx 5 --show
    python project.py --skip-download --skip-ocr --eval-limit 50
    python project.py --image path/to/vehicle.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for running the modular DIP pipeline."""
    parser = argparse.ArgumentParser(
        description="Bilingual English & Bengali License Plate Detection, DIP Pipeline & Logger"
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Root directory containing data/, logs/, and models/ (default: script directory).",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Optional path to a single vehicle image to run end-to-end (Stages 1-6 + logger).",
    )
    parser.add_argument(
        "--dataset-label",
        type=str,
        default="demo",
        help="Dataset label recorded in logs/plate_log.csv when using --image (default: demo).",
    )
    parser.add_argument("--bn-idx", type=int, default=0, help="Bengali walkthrough sample index (default: 0).")
    parser.add_argument("--en-idx", type=int, default=0, help="English walkthrough sample index (default: 0).")
    parser.add_argument("--bn-file", type=str, default=None, help="Pin an exact Bengali filename for walkthrough.")
    parser.add_argument("--en-file", type=str, default=None, help="Pin an exact English filename for walkthrough.")
    parser.add_argument(
        "--compare-lang",
        choices=("bengali", "english"),
        default="bengali",
        help="Language sample used for Stage 1 denoise & CLAHE comparisons (default: bengali).",
    )
    parser.add_argument(
        "--batch-limit",
        type=int,
        default=10,
        help="Number of samples per dataset for Stage 1 diagnostics (0 to skip, default: 10).",
    )
    parser.add_argument(
        "--eval-limit",
        type=int,
        default=50,
        help="Sample size for Stage 2 IoU benchmark (0 = full dataset, -1 = skip, default: 50).",
    )
    parser.add_argument(
        "--demo-count",
        type=int,
        default=5,
        help="Number of random Bengali & English vehicles for Stage 6 end-to-end demo (default: 5).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling (default: 42).")
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip Kaggle dataset download step and use existing local files.",
    )
    parser.add_argument(
        "--force-redownload",
        action="store_true",
        help="Force re-downloading datasets from Kaggle even if local copies exist.",
    )
    parser.add_argument(
        "--skip-ocr",
        action="store_true",
        help="Run Stages 1-5 and Stage 2 benchmark only (skip loading Surya OCR in Stage 6).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display matplotlib figures interactively (default: save figures only without blocking).",
    )
    return parser


def _run_single_image(args: argparse.Namespace, paths: dict) -> None:
    """Run the pipeline on a single user-supplied vehicle image."""
    from src.config import print_table
    from src.data_io import load_image
    from src.stage1_preprocess import preprocess_pipeline, visualize_preprocessing
    from src.stage2_localization import localize_plate_classical, visualize_localization
    from src.stage3_rectification import rectify_plate, visualize_rectification
    from src.stage45_segmentation import (
        segment_plate_pipeline,
        visualize_binarization_comparison,
        visualize_segmentation,
    )
    from src.stage6_ocr_logger import PlateLogger, get_surya_predictors, run_full_dip_pipeline

    plate_logger = PlateLogger(paths["logs"] / "plate_log.csv")
    if args.skip_ocr:
        img = load_image(args.image)
        s1 = preprocess_pipeline(img, denoise_method="bilateral", apply_sharpening=True)
        s2 = localize_plate_classical(s1)
        stem = Path(args.image).stem
        visualize_preprocessing(s1, title_prefix=stem, save_path=paths["stage_viz"] / f"stage1_{stem}.png", show=args.show)
        visualize_localization(s1, s2, title_prefix=stem, save_path=paths["stage_viz"] / f"stage2_{stem}.png", show=args.show)
        if s2["best_crop"] is not None and s2["best_crop"].size > 0:
            s3 = rectify_plate(s2["best_crop"], target_height=160, try_perspective=True)
            s45 = segment_plate_pipeline(s3["rectified"], binarize_method="sauvola")
            visualize_rectification(s3, title_prefix=stem, save_path=paths["stage_viz"] / f"stage3_{stem}.png", show=args.show)
            visualize_binarization_comparison(s45, title_prefix=stem, save_path=paths["stage_viz"] / f"stage4_{stem}.png", show=args.show)
            visualize_segmentation(s45, title_prefix=stem, save_path=paths["stage_viz"] / f"stage5_{stem}.png", show=args.show)
            print(f"[{stem}] Localized & segmented (layout={s45['layout']}); OCR skipped via --skip-ocr.")
        else:
            print(f"[{stem}] No plate localized by Stage 2 Classical.")
        return

    predictors = get_surya_predictors()
    res = run_full_dip_pipeline(
        args.image,
        dataset_label=args.dataset_label,
        use_gt_fallback=False,
        predictors=predictors,
        logger=plate_logger,
        crop_save_dir=paths["cropped_plates"],
    )
    if res["detected"]:
        s6 = res["stage6"]
        print(
            f"[{args.dataset_label.upper()}] {res['image_name']} ({res['crop_source']}) -> "
            f"Plate: '{s6['text']}' | Script={s6['script']} | Conf={s6['confidence']:.2f} | "
            f"Valid={s6['format_valid']} | Logged={res['logged']}"
        )
        print_table(f"Live Contents of {plate_logger.csv_path}", plate_logger.read_logs())
    else:
        print(f"[{args.dataset_label.upper()}] {res['image_name']} -> No plate localized by Stage 2 Classical.")


def main(argv: Optional[List[str]] = None) -> None:
    """Main entry point for the modularized DIP License Plate Detection & Logger program."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = build_arg_parser().parse_args(argv)

    import cv2
    import matplotlib
    import numpy as np
    import pandas as pd

    if not args.show:
        matplotlib.use("Agg")

    from src.config import init_project_dirs
    from src.data_io import download_and_organize_datasets, load_filtered_datasets
    from src.runners import (
        preview_ground_truth,
        run_stage1_walkthrough,
        run_stage2_benchmark,
        run_stage2_walkthrough,
        run_stage3_walkthrough,
        run_stage45_walkthrough,
        run_stage6_demo,
    )

    paths = init_project_dirs(args.project_root)
    print(f"Project Root : {paths['root']}")
    print(f"OpenCV       : {cv2.__version__} | NumPy: {np.__version__} | Pandas: {pd.__version__}")

    if args.image is not None:
        _run_single_image(args, paths)
        return

    if not args.skip_download:
        download_and_organize_datasets(paths, force_redownload=args.force_redownload)

    inventory = load_filtered_datasets(paths)
    bn_samples = inventory["bn_samples"]
    en_samples = inventory["en_samples"]

    if not bn_samples and not en_samples:
        print("No labeled dataset images found. Run without --skip-download or populate data/datasets/.")
        return

    preview_ground_truth(
        bn_samples,
        en_samples,
        paths,
        bn_idx=args.bn_idx,
        en_idx=args.en_idx,
        bn_filename=args.bn_file,
        en_filename=args.en_file,
        show=args.show,
    )

    stage1_results = run_stage1_walkthrough(
        bn_samples,
        en_samples,
        paths,
        bn_idx=args.bn_idx,
        en_idx=args.en_idx,
        bn_filename=args.bn_file,
        en_filename=args.en_file,
        compare_lang=args.compare_lang,
        batch_limit=args.batch_limit,
        show=args.show,
    )

    stage2_results = run_stage2_walkthrough(stage1_results, paths, show=args.show)

    if args.eval_limit >= 0:
        eval_lim = None if args.eval_limit == 0 else args.eval_limit
        run_stage2_benchmark(
            bn_samples,
            en_samples,
            paths,
            eval_limit=eval_lim,
            seed=args.seed,
            show=args.show,
        )

    stage3_results = run_stage3_walkthrough(stage1_results, stage2_results, paths, show=args.show)
    run_stage45_walkthrough(stage3_results, paths, show=args.show)

    if not args.skip_ocr:
        run_stage6_demo(
            bn_samples,
            en_samples,
            paths,
            demo_count=args.demo_count,
            seed=args.seed,
            show=args.show,
        )
    else:
        print("\nSkipped Stage 6 Surya OCR demo (--skip-ocr).")


if __name__ == "__main__":
    main()
