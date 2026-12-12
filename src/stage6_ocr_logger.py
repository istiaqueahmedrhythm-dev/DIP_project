"""Stage 6: Bilingual Surya OCR recognition, automated CSV plate logger, and end-to-end pipeline."""

from __future__ import annotations

import csv
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from src.data_io import compute_iou, load_image, save_image
from src.stage1_preprocess import preprocess_pipeline, unsharp_mask
from src.stage2_localization import crop_plate_with_padding, localize_plate_classical
from src.stage3_rectification import rectify_plate
from src.stage45_segmentation import segment_plate_pipeline

_SURYA_CACHE: Dict[str, Tuple[object, object]] = {}


def get_surya_predictors() -> Tuple[object, object]:
    """
    Load and cache Surya OCR (RecognitionPredictor, DetectionPredictor).
    Supports Surya v1 pure-PyTorch (FoundationPredictor, recommended on GPU/local)
    and automatically adapts if Surya v2+ (SuryaInferenceManager) is installed.
    """
    if "default" not in _SURYA_CACHE:
        try:
            from surya.detection import DetectionPredictor
            from surya.recognition import RecognitionPredictor
        except ImportError as exc:
            raise ImportError(
                "surya-ocr is required for Stage 6 recognition. "
                "Install with: pip install 'transformers>=4.50.0,<5.0.0' 'surya-ocr>=0.15.0,<0.18.0' "
                "(or pass --skip-ocr to run Stages 1-5 only)."
            ) from exc

        det_predictor = DetectionPredictor()
        try:
            from surya.foundation import FoundationPredictor

            print("Initializing Surya OCR (v1 PyTorch FoundationPredictor + RecognitionPredictor)...")
            foundation = FoundationPredictor()
            rec_predictor = RecognitionPredictor(foundation)
        except ImportError:
            from surya.inference import SuryaInferenceManager

            print("Initializing Surya OCR (v2 SuryaInferenceManager + RecognitionPredictor)...")
            manager = SuryaInferenceManager()
            rec_predictor = RecognitionPredictor(manager)
        _SURYA_CACHE["default"] = (rec_predictor, det_predictor)
    return _SURYA_CACHE["default"]


def pad_white_border(image: np.ndarray, pad: int = 16) -> np.ndarray:
    """Add a clean white margin around the plate so edge characters are never clipped by OCR."""
    color = (255, 255, 255) if image.ndim == 3 else 255
    return cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=color)


def prepare_ocr_variants(
    rectified_bgr: np.ndarray,
    seg_results: Dict[str, object],
    pad: int = 16,
) -> Dict[str, np.ndarray]:
    """
    Build dark-text-on-bright-background OCR variants from Stages 3-5 outputs:
    - 'dip_normalized': Deskewed + polarity & shadow-normalized grayscale + gentle unsharp + white padding
    - 'dip_binary_clean': Un-inverted cleaned Sauvola binary (black text on white) + white padding
    """
    norm_sharp = unsharp_mask(seg_results["normalized"], sigma=1.0, strength=0.8)
    dip_norm = pad_white_border(norm_sharp, pad=pad)
    dip_bin = pad_white_border(255 - seg_results["clean_binary"], pad=pad)
    return {
        "dip_normalized": dip_norm,
        "dip_binary_clean": dip_bin,
    }


def _sort_surya_reading_order(text_lines: List[object]) -> List[Tuple[str, float]]:
    """Sort Surya TextLine predictions top-to-bottom by row, then left-to-right within each row."""
    if not text_lines:
        return []

    items = []
    heights = []
    for line in text_lines:
        raw_t = str(getattr(line, "text", "") or "")
        text = re.sub(r"<[^>]+>", " ", raw_t).strip()
        if not text:
            continue
        conf_val = getattr(line, "confidence", None)
        conf = float(conf_val) if conf_val is not None else 0.0
        bbox = getattr(line, "bbox", None)
        if bbox is not None and len(bbox) == 4:
            x1, y1, x2, y2 = map(float, bbox)
        else:
            x1, y1, x2, y2 = 0.0, float(len(items) * 20), 100.0, float(len(items) * 20 + 18)
        cy = 0.5 * (y1 + y2)
        h = max(1.0, y2 - y1)
        heights.append(h)
        items.append((cy, x1, text, conf))

    if not items:
        return []

    line_tol = 0.55 * float(np.median(heights))
    items.sort(key=lambda t: t[0])

    rows: List[List[Tuple]] = []
    for item in items:
        if not rows or abs(item[0] - rows[-1][0][0]) > line_tol:
            rows.append([item])
        else:
            rows[-1].append(item)

    ordered: List[Tuple[str, float]] = []
    for row in rows:
        row.sort(key=lambda t: t[1])
        ordered.extend([(text, conf) for (_, _, text, conf) in row])
    return ordered


def detect_script(text: str) -> str:
    """Classify recognized plate text as 'BN' (Bengali), 'EN' (English), 'MIXED', or 'UNKNOWN'."""
    bn_count = len(re.findall(r"[\u0980-\u09FF]", text))
    en_count = len(re.findall(r"[A-Za-z0-9]", text))
    if bn_count == 0 and en_count == 0:
        return "UNKNOWN"
    if bn_count > 0 and en_count == 0:
        return "BN"
    if en_count > 0 and bn_count == 0:
        return "EN"
    return "BN" if bn_count >= 2 * en_count else ("EN" if en_count >= 2 * bn_count else "MIXED")


def clean_plate_text(raw_text: str, script: Optional[str] = None) -> str:
    """Remove stray OCR noise symbols while keeping Bengali script, ASCII alphanumerics & hyphens."""
    cleaned = re.sub(r"[^\u0980-\u09FFA-Za-z0-9\-\s]", " ", raw_text)
    cleaned = re.sub(r"\s*-\s*", "-", cleaned)
    cleaned = re.sub(r"-+", "-", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -")
    detected = script or detect_script(cleaned)
    if detected == "EN":
        cleaned = cleaned.upper()
    return cleaned


def validate_plate_format(text: str) -> bool:
    """Check whether recognized text looks like a plausible plate (>=4 valid chars, >=2 digits)."""
    valid_chars = re.findall(r"[\u0980-\u09FFA-Za-z0-9]", text)
    digits = re.findall(r"[0-9\u09E6-\u09EF]", text)
    return len(valid_chars) >= 4 and len(digits) >= 2


def _to_pil_rgb(image: np.ndarray) -> Image.Image:
    """Convert OpenCV BGR or Grayscale NumPy array to a PIL RGB Image for Surya OCR."""
    if image.ndim == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def run_surya_ocr_on_image(image: np.ndarray, predictors=None) -> Dict[str, object]:
    """Run Surya OCR on a single plate image, returning cleaned text, script, confidence & validity."""
    empty = {"raw_text": "", "text": "", "script": "UNKNOWN", "confidence": 0.0, "format_valid": False, "tokens": []}
    if image is None or image.size == 0:
        return empty

    rec_predictor, det_predictor = predictors if predictors is not None else get_surya_predictors()
    pil_img = _to_pil_rgb(image)

    try:
        preds = rec_predictor([pil_img], det_predictor=det_predictor)
    except TypeError:
        preds = rec_predictor([pil_img])

    text_lines = getattr(preds[0], "text_lines", []) if preds else []
    ordered = _sort_surya_reading_order(text_lines)
    if not ordered:
        return empty

    raw_text = " ".join(t for (t, _) in ordered)
    confs = [c for (_, c) in ordered]
    script = detect_script(raw_text)
    cleaned = clean_plate_text(raw_text, script=script)
    return {
        "raw_text": raw_text,
        "text": cleaned,
        "script": detect_script(cleaned),
        "confidence": round(float(np.mean(confs)), 4),
        "format_valid": validate_plate_format(cleaned),
        "tokens": [(t, round(c, 3)) for (t, c) in ordered],
    }


def recognize_plate(
    rectified_bgr: np.ndarray,
    seg_results: Dict[str, object],
    predictors=None,
) -> Dict[str, object]:
    """
    Run Surya OCR on both DIP-enhanced variants ('dip_normalized' and 'dip_binary_clean')
    and pick the stronger valid reading.
    """
    variants = prepare_ocr_variants(rectified_bgr, seg_results)
    ocr = predictors if predictors is not None else get_surya_predictors()

    variant_outputs = {name: run_surya_ocr_on_image(img, predictors=ocr) for name, img in variants.items()}

    def _rank_key(item: Tuple[str, Dict[str, object]]) -> Tuple[int, float, int]:
        _, out = item
        return (int(out["format_valid"]), float(out["confidence"]), len(out["text"]))

    best_name, best_out = max(variant_outputs.items(), key=_rank_key)
    return {
        **best_out,
        "best_variant": best_name,
        "variants": variant_outputs,
    }


class PlateLogger:
    """
    Automated CSV plate number logger using UTF-8-SIG encoding (Excel-safe for Bengali Unicode).
    Supports per-image deduplication and real-time cooldown filtering.
    """

    COLUMNS = [
        "timestamp",
        "image_name",
        "dataset",
        "crop_source",
        "layout",
        "script",
        "plate_number",
        "confidence",
        "format_valid",
        "ocr_variant",
        "crop_path",
    ]

    def __init__(self, csv_path: Union[str, Path], cooldown_seconds: float = 0.0) -> None:
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.cooldown_seconds = float(cooldown_seconds)
        self._last_seen: Dict[str, float] = {}
        self._logged_pairs: set = set()
        self._ensure_header()

    def _ensure_header(self) -> None:
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            with self.csv_path.open("w", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow(self.COLUMNS)

    def log_plate(
        self,
        image_name: str,
        dataset: str,
        layout: str,
        script: str,
        plate_number: str,
        confidence: float,
        format_valid: bool,
        ocr_variant: str,
        crop_source: str = "Stage 2 Classical",
        crop_path: str = "",
        deduplicate_image: bool = True,
    ) -> bool:
        """Append one plate reading to CSV. Returns True if logged, False if skipped as duplicate/empty."""
        if not plate_number:
            return False

        now_ts = time.time()
        pair_key = (image_name, plate_number)
        if deduplicate_image and pair_key in self._logged_pairs:
            return False
        if self.cooldown_seconds > 0 and plate_number in self._last_seen:
            if now_ts - self._last_seen[plate_number] < self.cooldown_seconds:
                return False

        row = [
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            image_name,
            dataset,
            crop_source,
            layout,
            script,
            plate_number,
            round(float(confidence), 4),
            bool(format_valid),
            ocr_variant,
            str(crop_path),
        ]
        with self.csv_path.open("a", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow(row)

        self._logged_pairs.add(pair_key)
        self._last_seen[plate_number] = now_ts
        return True

    def read_logs(self) -> pd.DataFrame:
        """Read the plate log CSV back into a Pandas DataFrame."""
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            return pd.DataFrame(columns=self.COLUMNS)
        return pd.read_csv(self.csv_path, encoding="utf-8-sig")


def run_full_dip_pipeline(
    image_path: Union[str, Path],
    dataset_label: str = "demo",
    gt_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
    use_gt_fallback: bool = False,
    predictors=None,
    logger: Optional[PlateLogger] = None,
    crop_save_dir: Optional[Path] = None,
) -> Dict[str, object]:
    """Run the full End-to-End Mid-Term DIP Pipeline (Stages 1 -> 6 + Logger) on one image."""
    img_path = Path(image_path)
    img = load_image(img_path)
    s1 = preprocess_pipeline(img, denoise_method="bilateral", apply_sharpening=False)
    s2 = localize_plate_classical(s1)

    crop_source = "Stage 2 Classical"
    plate_crop = s2["best_crop"] if (s2["best_crop"] is not None and s2["best_crop"].size > 0) else None
    if use_gt_fallback and gt_boxes:
        if s2["best_box_orig"] is None or max(compute_iou(s2["best_box_orig"], gt) for gt in gt_boxes) < 0.3:
            plate_crop = crop_plate_with_padding(img, gt_boxes[0], pad_ratio=0.05)
            crop_source = "GT Fallback"

    if plate_crop is None or plate_crop.size == 0:
        return {"image_name": img_path.name, "detected": False, "crop_source": "None"}

    s3 = rectify_plate(plate_crop, target_height=160, try_perspective=True)
    s45 = segment_plate_pipeline(s3["rectified"], binarize_method="sauvola")
    s6 = recognize_plate(s3["rectified"], s45, predictors=predictors)

    saved_crop = ""
    if crop_save_dir is not None:
        out_p = Path(crop_save_dir) / f"{dataset_label}_{img_path.stem}_final.png"
        save_image(out_p, s3["rectified"])
        saved_crop = str(out_p)

    logged = False
    if logger is not None:
        logged = logger.log_plate(
            image_name=img_path.name,
            dataset=dataset_label,
            layout=s45["layout"],
            script=s6["script"],
            plate_number=s6["text"],
            confidence=s6["confidence"],
            format_valid=s6["format_valid"],
            ocr_variant=s6["best_variant"],
            crop_source=crop_source,
            crop_path=saved_crop,
        )

    return {
        "image_name": img_path.name,
        "detected": True,
        "crop_source": crop_source,
        "stage1": s1,
        "stage2": s2,
        "stage3": s3,
        "stage45": s45,
        "stage6": s6,
        "logged": logged,
    }
