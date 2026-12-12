"""Dataset download, Unicode-safe image I/O, unified VOC/YOLO annotations, and filtering."""

from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from src.config import (
    ANNOTATION_EXTENSIONS,
    DATASET_CONFIGS,
    IGNORED_TXT_STEMS,
    IMAGE_EXTENSIONS,
)


def _print_top_tree(root: Path, max_depth: int = 2) -> None:
    """Print top-level folder layout of a downloaded Kaggle dataset for transparency."""
    print(f"  Downloaded layout ({root.name}):")
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if p.is_dir() and len(rel.parts) <= max_depth:
            n_files = sum(1 for x in p.iterdir() if x.is_file())
            print(f"    {'  ' * (len(rel.parts) - 1)}[DIR] {rel.as_posix()}/ ({n_files} files)")


def _copy_paired_dataset(
    src_root: Path,
    img_dest: Path,
    ann_dest: Path,
) -> Tuple[int, int]:
    """Recursively collect images + paired .xml/.txt annotations into clean folders."""
    img_dest.mkdir(parents=True, exist_ok=True)
    ann_dest.mkdir(parents=True, exist_ok=True)

    ann_by_stem: Dict[str, List[Path]] = {}
    for ext in ANNOTATION_EXTENSIONS:
        for ann_file in src_root.rglob(f"*{ext}"):
            if not ann_file.is_file():
                continue
            if ext == ".txt" and ann_file.stem.lower() in IGNORED_TXT_STEMS:
                continue
            ann_by_stem.setdefault(ann_file.stem, []).append(ann_file)

    used_names: Dict[str, int] = {}
    img_count, ann_count = 0, 0

    for img_file in sorted(src_root.rglob("*")):
        if not img_file.is_file() or img_file.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        candidates = ann_by_stem.get(img_file.stem, [])
        matched_ann: Optional[Path] = None
        if len(candidates) == 1:
            matched_ann = candidates[0]
        elif len(candidates) > 1:
            img_parts = set(img_file.parts)
            matched_ann = max(candidates, key=lambda p: len(img_parts.intersection(p.parts)))

        base_stem = img_file.stem
        count = used_names.get(base_stem, 0)
        used_names[base_stem] = count + 1
        final_stem = base_stem if count == 0 else f"{base_stem}_{count}"

        shutil.copy2(img_file, img_dest / f"{final_stem}{img_file.suffix.lower()}")
        img_count += 1

        if matched_ann is not None:
            shutil.copy2(matched_ann, ann_dest / f"{final_stem}{matched_ann.suffix.lower()}")
            ann_count += 1

    return img_count, ann_count


def _find_subset_roots(downloaded_path: Path) -> Tuple[Path, Optional[Path]]:
    """
    Detect if a downloaded dataset splits into a Plate Localization folder vs. a
    Character Recognition (cropped plates) folder so Stage 2 never mixes them.
    """
    loc_root: Optional[Path] = None
    rec_root: Optional[Path] = None
    for d in sorted(downloaded_path.rglob("*")):
        if not d.is_dir():
            continue
        name = d.name.lower()
        if loc_root is None and any(k in name for k in ("localiz", "detect", "vehicle")):
            loc_root = d
        if rec_root is None and any(k in name for k in ("recogn", "char", "ocr")):
            rec_root = d
    if loc_root is not None and rec_root is not None and loc_root != rec_root:
        return loc_root, rec_root
    return downloaded_path, None


def download_and_organize_datasets(
    paths: Dict[str, Path],
    force_redownload: bool = False,
) -> None:
    """Download both Kaggle datasets via kagglehub and organize images/annotations."""
    targets = [
        ("bengali", paths["bn_images"], paths["bn_annotations"]),
        ("english", paths["en_images"], paths["en_annotations"]),
    ]

    kagglehub = None
    for key, img_dest, ann_dest in targets:
        cfg = DATASET_CONFIGS[key]
        existing = [p for p in img_dest.glob("*.*") if p.suffix.lower() in IMAGE_EXTENSIONS]
        if existing and not force_redownload:
            print(
                f"[{key.upper()}] Already present ({len(existing)} images in {img_dest}). "
                f"Skipping download (pass --force-redownload to refresh)."
            )
            continue

        if kagglehub is None:
            try:
                import kagglehub as _kagglehub

                kagglehub = _kagglehub
            except ImportError as exc:
                raise ImportError(
                    "kagglehub is required to download datasets. "
                    "Install dependencies with: pip install -r requirements.txt"
                ) from exc

        print(f"[{key.upper()}] Downloading '{cfg['name']}' by {cfg['author']} ({cfg['slug']})...")
        downloaded_path = Path(kagglehub.dataset_download(cfg["slug"]))
        _print_top_tree(downloaded_path, max_depth=2)

        if key == "bengali":
            loc_root, rec_root = _find_subset_roots(downloaded_path)
            n_img, n_ann = _copy_paired_dataset(loc_root, img_dest=img_dest, ann_dest=ann_dest)
            print(f"[BENGALI Localization] Organized {n_img} images and {n_ann} annotations (from {loc_root.name}).")
            if rec_root is not None:
                r_img, r_ann = _copy_paired_dataset(
                    rec_root, img_dest=paths["bn_ocr_images"], ann_dest=paths["bn_ocr_annotations"]
                )
                print(
                    f"[BENGALI Char-OCR Subset] Organized {r_img} crops and {r_ann} annotations "
                    f"(from {rec_root.name})."
                )
        else:
            n_img, n_ann = _copy_paired_dataset(downloaded_path, img_dest=img_dest, ann_dest=ann_dest)
            print(f"[{key.upper()}] Organized {n_img} images and {n_ann} annotations.")


def load_image(image_path: Union[str, Path]) -> np.ndarray:
    """Load an image in BGR format (handles Unicode / Bengali filenames cleanly)."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to decode image: {path}")
    return image


def save_image(image_path: Union[str, Path], image: np.ndarray) -> None:
    """Save a BGR image cleanly (supports Unicode / Bengali filenames on Windows & Linux)."""
    path = Path(image_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix if path.suffix else ".png"
    ok, buf = cv2.imencode(ext, image)
    if not ok:
        raise ValueError(f"Failed to encode image: {path}")
    buf.tofile(str(path))


def load_dataset_entries(
    dataset_dir: Union[str, Path],
    ann_format: str = "auto",
    limit: Optional[int] = None,
) -> List[Dict[str, object]]:
    """Return paired (image_path, ann_path, ann_format) records; auto-detects .xml (VOC) or .txt (YOLO)."""
    base = Path(dataset_dir)
    img_dir = base / "images"
    ann_dir = base / "annotations"

    if not img_dir.exists():
        return []

    entries: List[Dict[str, object]] = []
    for img_path in sorted(img_dir.glob("*.*")):
        if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        ann_path: Optional[Path] = None
        resolved_fmt = ann_format
        if ann_format == "auto":
            xml_p = ann_dir / f"{img_path.stem}.xml"
            txt_p = ann_dir / f"{img_path.stem}.txt"
            if xml_p.exists():
                ann_path, resolved_fmt = xml_p, "voc"
            elif txt_p.exists():
                ann_path, resolved_fmt = txt_p, "yolo"
            else:
                ann_path, resolved_fmt = None, "none"
        else:
            ext = ".txt" if ann_format == "yolo" else ".xml"
            cand = ann_dir / f"{img_path.stem}{ext}"
            ann_path = cand if cand.exists() else None

        entries.append(
            {
                "image_path": img_path,
                "ann_path": ann_path,
                "ann_format": resolved_fmt,
            }
        )
        if limit is not None and len(entries) >= limit:
            break
    return entries


def read_gt_boxes(
    ann_path: Optional[Path],
    ann_format: str,
    img_w: int,
    img_h: int,
) -> List[Tuple[int, int, int, int]]:
    """Parse YOLO .txt or Pascal VOC .xml into pixel boxes [(x1, y1, x2, y2), ...]."""
    if ann_path is None or not Path(ann_path).exists():
        return []

    boxes: List[Tuple[int, int, int, int]] = []
    ann_path = Path(ann_path)

    if ann_format == "yolo":
        for line in ann_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                nums = [float(p) for p in parts[1:]]
            except ValueError:
                continue
            if len(nums) == 4:
                xc, yc, w, h = nums
                x1 = max(0, int(round((xc - w / 2.0) * img_w)))
                y1 = max(0, int(round((yc - h / 2.0) * img_h)))
                x2 = min(img_w - 1, int(round((xc + w / 2.0) * img_w)))
                y2 = min(img_h - 1, int(round((yc + h / 2.0) * img_h)))
            elif len(nums) >= 6 and len(nums) % 2 == 0:
                xs, ys = nums[0::2], nums[1::2]
                x1 = max(0, int(round(min(xs) * img_w)))
                y1 = max(0, int(round(min(ys) * img_h)))
                x2 = min(img_w - 1, int(round(max(xs) * img_w)))
                y2 = min(img_h - 1, int(round(max(ys) * img_h)))
            else:
                continue
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2))
    elif ann_format == "voc":
        root = ET.parse(ann_path).getroot()
        plate_boxes: List[Tuple[int, int, int, int]] = []
        all_boxes: List[Tuple[int, int, int, int]] = []
        for obj in root.findall("object"):
            bnd = obj.find("bndbox")
            if bnd is None:
                continue
            x1 = max(0, int(round(float(bnd.find("xmin").text))))
            y1 = max(0, int(round(float(bnd.find("ymin").text))))
            x2 = min(img_w - 1, int(round(float(bnd.find("xmax").text))))
            y2 = min(img_h - 1, int(round(float(bnd.find("ymax").text))))
            if x2 <= x1 or y2 <= y1:
                continue
            all_boxes.append((x1, y1, x2, y2))
            name_el = obj.find("name")
            name_txt = name_el.text.strip().lower() if (name_el is not None and name_el.text) else ""
            if any(k in name_txt for k in ("plate", "licence", "license", "lp")):
                plate_boxes.append((x1, y1, x2, y2))
        if plate_boxes:
            boxes = plate_boxes
        elif len(all_boxes) > 3:
            boxes = [
                (
                    min(b[0] for b in all_boxes),
                    min(b[1] for b in all_boxes),
                    max(b[2] for b in all_boxes),
                    max(b[3] for b in all_boxes),
                )
            ]
        else:
            boxes = all_boxes
    else:
        raise ValueError(f"Unsupported annotation format: {ann_format}")

    return boxes


def compute_iou(
    box_a: Tuple[int, int, int, int],
    box_b: Tuple[int, int, int, int],
) -> float:
    """Compute Intersection over Union (IoU) between two (x1, y1, x2, y2) boxes."""
    x_a, y_a = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    x_b, y_b = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0, x_b - x_a) * max(0, y_b - y_a)
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return float(inter) / float(union) if union > 0 else 0.0


def draw_gt_boxes(
    image: np.ndarray,
    boxes: List[Tuple[int, int, int, int]],
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 3,
) -> np.ndarray:
    """Return a copy of the BGR image with ground-truth boxes drawn."""
    vis = image.copy()
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
    return vis


def _has_valid_label(entry: Dict[str, object]) -> bool:
    """Return True only if the image has an annotation file containing at least one bounding box."""
    ann = entry["ann_path"]
    if ann is None or not Path(ann).exists():
        return False
    fmt = entry["ann_format"]
    if fmt == "yolo":
        for line in Path(ann).read_text(encoding="utf-8").splitlines():
            if len(line.strip().split()) >= 5:
                return True
        return False
    if fmt == "voc":
        try:
            root = ET.parse(ann).getroot()
            return any(obj.find("bndbox") is not None for obj in root.findall("object"))
        except ET.ParseError:
            return False
    return False


def pick_sample(
    samples: List[Dict[str, object]],
    idx: int = 0,
    filename: Optional[str] = None,
) -> Optional[Dict[str, object]]:
    """Select a sample by exact filename (if given) or clamped index."""
    if not samples:
        return None
    if filename:
        matched = next((s for s in samples if s["image_path"].name == filename), None)
        if matched is not None:
            return matched
        print(f"Warning: filename '{filename}' not found; falling back to idx={idx}.")
    return samples[min(max(0, idx), len(samples) - 1)]


def load_filtered_datasets(paths: Dict[str, Path]) -> Dict[str, List[Dict[str, object]]]:
    """
    Load Bengali and English datasets, keeping only plate-labeled images for mid-term DIP
    evaluation while preserving no-plate background shots (`bn_no_plate_samples`) for YOLO training.
    """
    bn_all = load_dataset_entries(paths["bn_dir"], ann_format="auto")
    bn_ocr_crops = load_dataset_entries(paths["bn_ocr_dir"], ann_format="auto")
    en_all = load_dataset_entries(paths["en_dir"], ann_format="auto")

    bn_samples = [s for s in bn_all if _has_valid_label(s)]
    bn_no_plate = [s for s in bn_all if not _has_valid_label(s)]
    en_samples = [s for s in en_all if _has_valid_label(s)]
    en_no_plate = [s for s in en_all if not _has_valid_label(s)]

    bn_fmts = sorted({s["ann_format"] for s in bn_samples})
    en_fmts = sorted({s["ann_format"] for s in en_samples})

    print(
        f"Bengali dataset : {len(bn_samples)} plate-labeled images kept (formats={bn_fmts}) | "
        f"{len(bn_no_plate)} no-plate/unlabeled background images excluded for mid-term (keep for YOLO training!)"
    )
    if bn_ocr_crops:
        print(f"Bengali OCR subset : {len(bn_ocr_crops)} cropped plate images available for future YOLO/CRNN OCR training")
    print(
        f"English dataset : {len(en_samples)} plate-labeled images kept (formats={en_fmts}) | "
        f"{len(en_no_plate)} excluded"
    )

    return {
        "bn_all": bn_all,
        "bn_samples": bn_samples,
        "bn_no_plate_samples": bn_no_plate,
        "bn_ocr_crops": bn_ocr_crops,
        "en_all": en_all,
        "en_samples": en_samples,
        "en_no_plate_samples": en_no_plate,
    }
