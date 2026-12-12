"""High-level walkthrough, benchmark, synthetic tilt validation, and end-to-end demo runners."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from src.config import get_pyplot, print_table
from src.data_io import (
    compute_iou,
    draw_gt_boxes,
    load_image,
    pick_sample,
    read_gt_boxes,
    save_image,
)
from src.stage1_preprocess import (
    compare_denoise_filters,
    compare_histogram_equalization,
    preprocess_pipeline,
    visualize_preprocessing,
)
from src.stage2_localization import (
    crop_plate_with_padding,
    evaluate_classical_localization,
    localize_plate_classical,
    visualize_localization,
)
from src.stage3_rectification import (
    rectify_plate,
    rotate_plate_affine,
    visualize_rectification,
)
from src.stage45_segmentation import (
    segment_plate_pipeline,
    visualize_binarization_comparison,
    visualize_segmentation,
)
from src.stage6_ocr_logger import (
    PlateLogger,
    get_surya_predictors,
    run_full_dip_pipeline,
)


def preview_ground_truth(
    bn_samples: List[Dict[str, object]],
    en_samples: List[Dict[str, object]],
    paths: Dict[str, Path],
    bn_idx: int = 0,
    en_idx: int = 0,
    bn_filename: Optional[str] = None,
    en_filename: Optional[str] = None,
    show: bool = False,
) -> None:
    """Save (and optionally display) 1 labeled Bengali + 1 labeled English image with GT boxes."""
    plt = get_pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    preview_specs = [
        ("Bengali Plate (GT)", bn_samples, bn_idx, bn_filename),
        ("English Plate (GT)", en_samples, en_idx, en_filename),
    ]
    for ax, (label, samples, idx, fname) in zip(axes, preview_specs):
        sample = pick_sample(samples, idx=idx, filename=fname)
        if sample is None:
            ax.set_title(f"{label}: No labeled images found")
            ax.axis("off")
            continue
        img = load_image(sample["image_path"])
        h, w = img.shape[:2]
        boxes = read_gt_boxes(sample["ann_path"], sample["ann_format"], w, h)
        vis = draw_gt_boxes(img, boxes)
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{label} — {sample['image_path'].name} ({len(boxes)} box)", fontsize=11)
        ax.axis("off")

    plt.tight_layout()
    out_path = paths["stage_viz"] / "gt_preview.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    print(f"Saved ground-truth preview -> {out_path}")


def run_stage1_walkthrough(
    bn_samples: List[Dict[str, object]],
    en_samples: List[Dict[str, object]],
    paths: Dict[str, Path],
    bn_idx: int = 0,
    en_idx: int = 0,
    bn_filename: Optional[str] = None,
    en_filename: Optional[str] = None,
    compare_lang: str = "bengali",
    batch_limit: int = 10,
    show: bool = False,
) -> Dict[str, Tuple[Dict[str, object], Dict[str, object]]]:
    """Run Stage 1 pre-processing visualizations, filter/CLAHE comparisons & batch diagnostics."""
    stage1_results: Dict[str, Tuple[Dict[str, object], Dict[str, object]]] = {}
    for lang, samples, idx, fname in [
        ("bengali", bn_samples, bn_idx, bn_filename),
        ("english", en_samples, en_idx, en_filename),
    ]:
        sample = pick_sample(samples, idx=idx, filename=fname)
        if sample is None:
            print(f"[{lang.upper()}] No labeled samples available.")
            continue

        img = load_image(sample["image_path"])
        res = preprocess_pipeline(img, denoise_method="bilateral", apply_sharpening=True)
        stage1_results[lang] = (sample, res)

        out_path = paths["stage_viz"] / f"stage1_{lang}_pipeline.png"
        visualize_preprocessing(
            res,
            title_prefix=f"{lang.title()} ({sample['image_path'].name})",
            save_path=out_path,
            show=show,
        )
        print(f"[STAGE 1] Saved {lang} pipeline visualization -> {out_path}")

    if compare_lang in stage1_results:
        sample, res = stage1_results[compare_lang]
        print(f"Comparing DIP filters & histogram equalization on: {sample['image_path'].name}")
        compare_denoise_filters(
            res["gamma"],
            save_path=paths["stage_viz"] / f"stage1_{compare_lang}_denoise_comparison.png",
            show=show,
        )
        compare_histogram_equalization(
            res["denoised"],
            save_path=paths["stage_viz"] / f"stage1_{compare_lang}_clahe_comparison.png",
            show=show,
        )

    if batch_limit > 0:
        rows = []
        for lang, samples in [("bengali", bn_samples[:batch_limit]), ("english", en_samples[:batch_limit])]:
            for sample in samples:
                img = load_image(sample["image_path"])
                h, w = img.shape[:2]
                gt_boxes = read_gt_boxes(sample["ann_path"], sample["ann_format"], w, h)
                res = preprocess_pipeline(img, denoise_method="bilateral", apply_sharpening=True)
                rows.append(
                    {
                        "language": lang,
                        "filename": sample["image_path"].name,
                        "orig_size": f"{w}x{h}",
                        "gt_plates": len(gt_boxes),
                        "auto_gamma": res["used_gamma"],
                        "sharpness_before": res["sharpness_before"],
                        "sharpness_after": res["sharpness_after"],
                    }
                )
        print_table("Stage 1 Batch Pre-processing Diagnostics", pd.DataFrame(rows))

    return stage1_results


def run_stage2_walkthrough(
    stage1_results: Dict[str, Tuple[Dict[str, object], Dict[str, object]]],
    paths: Dict[str, Path],
    show: bool = False,
) -> Dict[str, Dict[str, object]]:
    """Run Stage 2 classical DIP localization visual walkthrough on the selected samples."""
    stage2_results: Dict[str, Dict[str, object]] = {}

    for lang, (sample, s1_res) in stage1_results.items():
        orig_h, orig_w = s1_res["original"].shape[:2]
        gt_boxes = read_gt_boxes(sample["ann_path"], sample["ann_format"], orig_w, orig_h)

        loc_res = localize_plate_classical(s1_res)
        stage2_results[lang] = loc_res

        out_path = paths["stage_viz"] / f"stage2_{lang}_localization.png"
        visualize_localization(
            s1_res,
            loc_res,
            gt_boxes_orig=gt_boxes,
            title_prefix=f"{lang.title()} ({sample['image_path'].name})",
            save_path=out_path,
            show=show,
        )

        if loc_res["best_crop"] is not None and loc_res["best_crop"].size > 0:
            crop_out = paths["cropped_plates"] / f"{lang}_{sample['image_path'].stem}_crop.png"
            save_image(crop_out, loc_res["best_crop"])
            print(f"[{lang.upper()}] Saved extracted plate crop -> {crop_out}")

        if loc_res["candidates"]:
            cand_df = pd.DataFrame(
                [
                    {
                        "rank": i + 1,
                        "pass": c["pass"],
                        "score": c["score"],
                        "trans": c["trans_score"],
                        "edge": c["edge_score"],
                        "contrast": c["contrast_score"],
                        "extent": c["extent"],
                        "aspect_ratio": c["aspect_ratio"],
                    }
                    for i, c in enumerate(loc_res["candidates"][:5])
                ]
            )
            print_table(f"Stage 2 Top-5 Candidates ({lang.title()})", cand_df)

    return stage2_results


def run_stage2_benchmark(
    bn_samples: List[Dict[str, object]],
    en_samples: List[Dict[str, object]],
    paths: Dict[str, Path],
    eval_limit: Optional[int] = 50,
    seed: int = 42,
    show: bool = False,
) -> Dict[str, Dict[str, object]]:
    """Run Stage 2 IoU/Recall benchmark and plot 2 Best Hits vs. 2 Failure Cases per dataset."""
    plt = get_pyplot()
    bench_rows = []
    eval_details: Dict[str, Dict[str, object]] = {}

    for lang, samples in [("Bengali (GT)", bn_samples), ("English (VOC GT)", en_samples)]:
        if not samples:
            continue
        summary = evaluate_classical_localization(
            samples, limit=eval_limit, iou_threshold=0.5, top_k=5, random_sample=True, seed=seed
        )
        eval_details[lang] = summary
        if summary["total"] > 0:
            bench_rows.append(
                {
                    "Dataset": lang,
                    "Evaluated": summary["total"],
                    "Top-1 (IoU>=0.5) %": summary["top1_acc_iou50"],
                    "Top-1 (IoU>=0.3) %": summary["top1_acc_iou30"],
                    "Top-5 Recall (IoU>=0.5) %": summary["top5_recall_iou50"],
                    "Mean Top-1 IoU": summary["mean_top1_iou"],
                    "Mean Top-5 IoU": summary["mean_topk_iou"],
                    "Avg ms/img": summary["avg_runtime_ms"],
                }
            )

    print_table("Stage 2 Classical DIP Localization Benchmark", pd.DataFrame(bench_rows))

    for lang, summary in eval_details.items():
        recs = summary.get("records", [])
        if len(recs) < 4:
            continue

        sorted_recs = sorted(recs, key=lambda r: r["top1_iou"], reverse=True)
        showcase = [
            ("Best Hit #1", sorted_recs[0]),
            ("Best Hit #2", sorted_recs[1]),
            ("Failure #1", sorted_recs[-1]),
            ("Failure #2", sorted_recs[-2]),
        ]

        fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
        for ax, (tag, rec) in zip(axes, showcase):
            vis = load_image(rec["image_path"])
            for gx1, gy1, gx2, gy2 in rec["gt_boxes"]:
                cv2.rectangle(vis, (gx1, gy1), (gx2, gy2), (0, 220, 0), 3)
            if rec["pred_box"] is not None:
                px1, py1, px2, py2 = rec["pred_box"]
                cv2.rectangle(vis, (px1, py1), (px2, py2), (0, 0, 255), 3)
            ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
            ax.set_title(
                f"{tag} | IoU={rec['top1_iou']:.2f} (Top5={rec['topk_iou']:.2f})\n{rec['filename']}",
                fontsize=9,
            )
            ax.axis("off")

        fig.suptitle(
            f"{lang} — Successes vs. Classical DIP Failure Cases (Green=GT, Red=Pred)",
            fontsize=12,
            fontweight="bold",
        )
        plt.tight_layout()
        safe_tag = "bengali" if "Bengali" in lang else "english"
        out_path = paths["stage_viz"] / f"stage2_{safe_tag}_hits_vs_failures.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        else:
            plt.close(fig)
        print(f"[STAGE 2] Saved hits vs. failures figure -> {out_path}")

    return eval_details


def run_stage3_walkthrough(
    stage1_results: Dict[str, Tuple[Dict[str, object], Dict[str, object]]],
    stage2_results: Dict[str, Dict[str, object]],
    paths: Dict[str, Path],
    show: bool = False,
) -> Dict[str, Dict[str, object]]:
    """Run Stage 3 rectification on cropped plates + synthetic +12/-10 degree tilt recovery test."""
    plt = get_pyplot()
    stage3_results: Dict[str, Dict[str, object]] = {}

    for lang, (sample, s1_res) in stage1_results.items():
        orig_img = s1_res["original"]
        orig_h, orig_w = orig_img.shape[:2]
        gt_boxes = read_gt_boxes(sample["ann_path"], sample["ann_format"], orig_w, orig_h)

        loc_res = stage2_results.get(lang)
        crop_source = "Stage 2 Pred"
        plate_crop = (
            loc_res["best_crop"]
            if (loc_res and loc_res["best_crop"] is not None and loc_res["best_crop"].size > 0)
            else None
        )

        if gt_boxes and loc_res and loc_res["best_box_orig"] is not None:
            iou_val = max(compute_iou(loc_res["best_box_orig"], gt) for gt in gt_boxes)
            if iou_val < 0.3:
                plate_crop = crop_plate_with_padding(orig_img, gt_boxes[0], pad_ratio=0.05)
                crop_source = f"GT Fallback (Stage 2 IoU={iou_val:.2f})"
        elif plate_crop is None and gt_boxes:
            plate_crop = crop_plate_with_padding(orig_img, gt_boxes[0], pad_ratio=0.05)
            crop_source = "GT Fallback (No Stage 2 Pred)"

        if plate_crop is None or plate_crop.size == 0:
            print(f"[{lang.upper()}] No plate crop available for Stage 3.")
            continue

        rect_res = rectify_plate(plate_crop, target_height=160, try_perspective=True)
        stage3_results[lang] = rect_res

        visualize_rectification(
            rect_res,
            title_prefix=f"{lang.title()} [{crop_source}]",
            save_path=paths["stage_viz"] / f"stage3_{lang}_rectification.png",
            show=show,
        )

        rect_out = paths["cropped_plates"] / f"{lang}_{sample['image_path'].stem}_rectified.png"
        save_image(rect_out, rect_res["rectified"])
        print(f"[{lang.upper()}] Saved rectified plate -> {rect_out}")

    test_lang = "bengali" if "bengali" in stage3_results else next(iter(stage3_results), None)
    if test_lang is not None:
        base_plate = stage3_results[test_lang]["rectified"]
        test_tilts = [12.0, -10.0]
        tilt_rows = []

        fig, axes = plt.subplots(len(test_tilts), 3, figsize=(13, 3.6 * len(test_tilts)))
        for row_idx, true_tilt in enumerate(test_tilts):
            tilted = rotate_plate_affine(base_plate, -true_tilt, border_mode=cv2.BORDER_REPLICATE, expand_canvas=True)
            recovered = rectify_plate(tilted, target_height=160, try_perspective=False)
            est_angle = recovered["estimated_angle_deg"]
            err_deg = abs(est_angle - true_tilt)

            tilt_rows.append(
                {
                    "Plate": test_lang.title(),
                    "True Tilt (°)": true_tilt,
                    "Estimated Angle (°)": est_angle,
                    "Abs Error (°)": round(err_deg, 2),
                    "Method": recovered["method"],
                }
            )

            axes[row_idx, 0].imshow(cv2.cvtColor(base_plate, cv2.COLOR_BGR2RGB))
            axes[row_idx, 0].set_title("Original Straight Plate", fontsize=10)
            axes[row_idx, 1].imshow(cv2.cvtColor(tilted, cv2.COLOR_BGR2RGB))
            axes[row_idx, 1].set_title(f"Synthetically Tilted ({true_tilt:+.1f}°)", fontsize=10)
            axes[row_idx, 2].imshow(cv2.cvtColor(recovered["rectified"], cv2.COLOR_BGR2RGB))
            axes[row_idx, 2].set_title(
                f"Recovered ({recovered['method']}: {est_angle:+.2f}°, err={err_deg:.2f}°)",
                fontsize=10,
            )
            for c in range(3):
                axes[row_idx, c].axis("off")

        fig.suptitle(
            f"Stage 3 Quantitative Validation — Synthetic Tilt Recovery ({test_lang.title()})",
            fontsize=12,
            fontweight="bold",
        )
        plt.tight_layout()
        out_path = paths["stage_viz"] / f"stage3_{test_lang}_synthetic_tilt_test.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        else:
            plt.close(fig)
        print_table("Stage 3 Synthetic Tilt Recovery Validation", pd.DataFrame(tilt_rows))

    return stage3_results


def run_stage45_walkthrough(
    stage3_results: Dict[str, Dict[str, object]],
    paths: Dict[str, Path],
    show: bool = False,
) -> Dict[str, Dict[str, object]]:
    """Run Stages 4-5 binarization, CC cleaning, projection profiles & token galleries."""
    plt = get_pyplot()
    stage45_results: Dict[str, Dict[str, object]] = {}
    seg_summary_rows = []

    for lang, rect_res in stage3_results.items():
        seg_res = segment_plate_pipeline(rect_res["rectified"], binarize_method="sauvola")
        stage45_results[lang] = seg_res

        visualize_binarization_comparison(
            seg_res,
            title_prefix=lang.title(),
            save_path=paths["stage_viz"] / f"stage4_{lang}_binarization.png",
            show=show,
        )
        visualize_segmentation(
            seg_res,
            title_prefix=lang.title(),
            save_path=paths["stage_viz"] / f"stage5_{lang}_segmentation.png",
            show=show,
        )

        all_tokens = [
            (f"L{line['line_index'] + 1}-{j + 1}", crop)
            for line in seg_res["lines"]
            for j, crop in enumerate(line["crops"])
        ]
        if all_tokens:
            n_show = min(len(all_tokens), 12)
            fig, axes = plt.subplots(1, n_show, figsize=(1.4 * n_show, 2.2))
            if n_show == 1:
                axes = [axes]
            for ax, (lbl, crop) in zip(axes, all_tokens[:n_show]):
                ax.imshow(crop, cmap="gray")
                ax.set_title(lbl, fontsize=9)
                ax.axis("off")
            fig.suptitle(f"{lang.title()} — Extracted Segmented Tokens (Left-to-Right)", fontsize=11, fontweight="bold")
            plt.tight_layout()
            fig.savefig(paths["stage_viz"] / f"stage5_{lang}_tokens.png", dpi=150, bbox_inches="tight")
            if show:
                plt.show()
            else:
                plt.close(fig)

        seg_summary_rows.append(
            {
                "Plate": lang.title(),
                "Detected Layout": seg_res["layout"],
                "Split Row": seg_res["split_row"],
                "Matra Row": seg_res["matra_row_global"],
                "Tokens per Line": [len(line["boxes"]) for line in seg_res["lines"]],
            }
        )

    if seg_summary_rows:
        print_table("Stages 4-5 Layout & Segmentation Summary", pd.DataFrame(seg_summary_rows))

    return stage45_results


def run_stage6_demo(
    bn_samples: List[Dict[str, object]],
    en_samples: List[Dict[str, object]],
    paths: Dict[str, Path],
    demo_count: int = 5,
    seed: int = 42,
    show: bool = False,
) -> List[Tuple[str, Dict[str, object]]]:
    """Run honest end-to-end Stage 1 -> Stage 6 -> Logger demo on random Bengali & English vehicles."""
    plt = get_pyplot()
    surya_predictors = get_surya_predictors()
    plate_logger = PlateLogger(paths["logs"] / "plate_log.csv")

    e2e_outputs: List[Tuple[str, Dict[str, object]]] = []
    rng = random.Random(seed)

    for lang, samples in [("bengali", bn_samples), ("english", en_samples)]:
        if not samples:
            continue
        chosen = rng.sample(samples, min(demo_count, len(samples)))
        for sample in chosen:
            res = run_full_dip_pipeline(
                sample["image_path"],
                dataset_label=lang,
                gt_boxes=None,
                use_gt_fallback=False,
                predictors=surya_predictors,
                logger=plate_logger,
                crop_save_dir=paths["cropped_plates"],
            )
            e2e_outputs.append((lang, res))
            if res["detected"]:
                s6 = res["stage6"]
                print(
                    f"[{lang.upper()}] {res['image_name']} ({res['crop_source']}) -> "
                    f"Plate: '{s6['text']}' | Script={s6['script']} | Conf={s6['confidence']:.2f} | "
                    f"Valid={s6['format_valid']} | Logged={res['logged']}"
                )
            else:
                print(f"[{lang.upper()}] {res['image_name']} -> No plate localized by Stage 2 Classical.")

    first_by_lang: Dict[str, Dict[str, object]] = {}
    for lang, res in e2e_outputs:
        if lang not in first_by_lang and res.get("detected"):
            first_by_lang[lang] = res

    if first_by_lang:
        fig, axes = plt.subplots(len(first_by_lang), 3, figsize=(15, 4 * len(first_by_lang)))
        if len(first_by_lang) == 1:
            axes = np.array([axes])
        for r, (lang, res) in enumerate(first_by_lang.items()):
            orig = res["stage1"]["original"].copy()
            if res["stage2"]["best_box_orig"] is not None:
                x1, y1, x2, y2 = res["stage2"]["best_box_orig"]
                cv2.rectangle(orig, (x1, y1), (x2, y2), (0, 0, 255), 3)
            axes[r, 0].imshow(cv2.cvtColor(orig, cv2.COLOR_BGR2RGB))
            axes[r, 0].set_title(f"{lang.title()}: Input & Stage 2 Box", fontsize=10)
            axes[r, 1].imshow(cv2.cvtColor(res["stage3"]["rectified"], cv2.COLOR_BGR2RGB))
            axes[r, 1].set_title(f"Stage 3 Rectified ({res['stage3']['method']})", fontsize=10)
            axes[r, 2].imshow(res["stage45"]["clean_binary"], cmap="gray")
            s6 = res["stage6"]
            axes[r, 2].set_title(
                f"Stage 4-6: Script={s6['script']} | Conf={s6['confidence']:.2f} | Valid={s6['format_valid']}",
                fontsize=10,
            )
            for c in range(3):
                axes[r, c].axis("off")
        fig.suptitle("End-to-End Mid-Term DIP Pipeline Summary", fontsize=13, fontweight="bold")
        plt.tight_layout()
        out_path = paths["stage_viz"] / "stage6_end_to_end_summary.png"
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        else:
            plt.close(fig)
        print(f"[STAGE 6] Saved end-to-end summary -> {out_path}")

    print_table(f"Live Contents of {plate_logger.csv_path}", plate_logger.read_logs())
    return e2e_outputs
