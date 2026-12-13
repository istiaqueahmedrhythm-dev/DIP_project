#!/usr/bin/env python3
"""
Step 1: Prepare a Unified Bilingual YOLO Dataset (`0: bn_plate`, `1: en_plate`).

Converts Bangladeshi Bangla (YOLO `.txt` / polygon) and English (Pascal VOC `.xml`)
annotations into unified normalized YOLO `.txt` labels, re-adds a configurable ratio
of negative (no-plate) background images with empty 0-byte `.txt` files, performs a
stratified train/val/test split, writes `dataset.yaml`, and validates every split.

Usage examples:
    python -m src.prepare_yolo_dataset
    python -m src.prepare_yolo_dataset --neg-ratio 0.15 --seed 42
    python -m src.prepare_yolo_dataset --en-oversample 2 --yaml-abs-path
    python -m src.prepare_yolo_dataset --skip-download --no-preview
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

# Allow running directly as `python src/prepare_yolo_dataset.py` as well as `python -m src.prepare_yolo_dataset`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CLASS_NAMES: Dict[int, str] = {
    0: "bn_plate",
    1: "en_plate",
}


def boxes_to_yolo_lines(
    boxes: Sequence[Tuple[int, int, int, int]],
    class_id: int,
    img_w: int,
    img_h: int,
) -> List[str]:
    """Convert pixel `(x1, y1, x2, y2)` boxes to normalized YOLO `cls xc yc bw bh` lines."""
    if img_w <= 0 or img_h <= 0:
        return []

    lines: List[str] = []
    for x1, y1, x2, y2 in boxes:
        cx1 = max(0.0, min(float(x1), float(img_w)))
        cy1 = max(0.0, min(float(y1), float(img_h)))
        cx2 = max(0.0, min(float(x2), float(img_w)))
        cy2 = max(0.0, min(float(y2), float(img_h)))
        bw = (cx2 - cx1) / float(img_w)
        bh = (cy2 - cy1) / float(img_h)
        if bw <= 1e-6 or bh <= 1e-6:
            continue
        xc = ((cx1 + cx2) * 0.5) / float(img_w)
        yc = ((cy1 + cy2) * 0.5) / float(img_h)
        xc = min(max(xc, 0.0), 1.0)
        yc = min(max(yc, 0.0), 1.0)
        bw = min(max(bw, 1e-6), 1.0)
        bh = min(max(bh, 1e-6), 1.0)
        lines.append(f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return lines


def stratified_split(
    items: Sequence[Dict[str, object]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[Dict[str, object]]]:
    """Deterministically shuffle and split a list into train / val / test buckets."""
    if train_ratio <= 0 or val_ratio < 0 or (train_ratio + val_ratio) >= 1.0:
        raise ValueError("Require train_ratio > 0, val_ratio >= 0, and train_ratio + val_ratio < 1.0")

    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    if n >= 3:
        n_train = max(1, min(n - 2, n_train))
        n_val = max(1, min(n - n_train - 1, n_val))

    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }


def write_dataset_yaml(
    out_dir: Path,
    use_abs_path: bool = False,
) -> Path:
    """Write Ultralytics-compatible `dataset.yaml` inside `out_dir`."""
    yaml_path = out_dir / "dataset.yaml"
    path_val = out_dir.resolve().as_posix() if use_abs_path else out_dir.as_posix()
    lines = [
        f"path: {path_val}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        "names:",
    ]
    for cid, cname in sorted(CLASS_NAMES.items()):
        lines.append(f"  {cid}: {cname}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def verify_yolo_dataset(out_dir: Path) -> Dict[str, Dict[str, int]]:
    """
    Validate every split in `out_dir`:
    - Every image has a paired `.txt` label file (and vice versa)
    - Every non-empty label line has 5 tokens, valid class ID, and normalized coords in [0, 1]
    Returns per-split statistics.
    """
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    stats: Dict[str, Dict[str, int]] = {}
    errors: List[str] = []

    for split in ("train", "val", "test"):
        img_dir = out_dir / "images" / split
        lbl_dir = out_dir / "labels" / split
        imgs = [p for p in sorted(img_dir.glob("*.*")) if p.suffix.lower() in image_exts] if img_dir.exists() else []
        lbls = sorted(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []

        img_stems = {p.stem for p in imgs}
        lbl_stems = {p.stem for p in lbls}
        if img_stems != lbl_stems:
            missing_lbl = len(img_stems - lbl_stems)
            missing_img = len(lbl_stems - img_stems)
            errors.append(f"[{split}] Stem mismatch: {missing_lbl} images missing labels, {missing_img} orphan labels")

        n_pos_imgs, n_neg_imgs = 0, 0
        bn_boxes, en_boxes = 0, 0

        for lbl_file in lbls:
            raw_lines = [ln.strip() for ln in lbl_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not raw_lines:
                n_neg_imgs += 1
                continue
            n_pos_imgs += 1
            for line_no, ln in enumerate(raw_lines, start=1):
                parts = ln.split()
                if len(parts) != 5:
                    errors.append(f"[{split}] {lbl_file.name}:{line_no} expected 5 fields, got {len(parts)}")
                    continue
                try:
                    cid = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:])
                except ValueError:
                    errors.append(f"[{split}] {lbl_file.name}:{line_no} non-numeric token")
                    continue
                if cid not in CLASS_NAMES:
                    errors.append(f"[{split}] {lbl_file.name}:{line_no} invalid class_id={cid}")
                if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                    errors.append(f"[{split}] {lbl_file.name}:{line_no} out-of-range coords ({xc}, {yc}, {bw}, {bh})")
                if cid == 0:
                    bn_boxes += 1
                elif cid == 1:
                    en_boxes += 1

        stats[split] = {
            "images": len(imgs),
            "positive_images": n_pos_imgs,
            "negative_images": n_neg_imgs,
            "bn_boxes": bn_boxes,
            "en_boxes": en_boxes,
        }

    if errors:
        preview = "\n".join(errors[:15])
        raise ValueError(f"YOLO dataset verification failed with {len(errors)} error(s):\n{preview}")

    return stats


def _get_image_size(image_path: Path) -> Tuple[int, int]:
    """Read `(width, height)` quickly using Pillow header read (falls back to OpenCV)."""
    try:
        from PIL import Image

        with Image.open(image_path) as im:
            return im.size  # (width, height)
    except Exception:
        from src.data_io import load_image

        img = load_image(image_path)
        h, w = img.shape[:2]
        return w, h


def _save_preview_grid(out_dir: Path, save_path: Path, seed: int = 42, show: bool = False) -> None:
    """Plot up to 6 random `train/` samples (Bangla, English, Negative) with reconstructed YOLO boxes."""
    import cv2
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    from src.config import get_pyplot
    from src.data_io import load_image

    plt = get_pyplot()
    img_dir = out_dir / "images" / "train"
    lbl_dir = out_dir / "labels" / "train"
    if not img_dir.exists():
        return

    rng = random.Random(seed)
    bn_imgs = sorted(img_dir.glob("bn_*.*"))
    en_imgs = sorted(img_dir.glob("en_*.*"))
    neg_imgs = sorted(img_dir.glob("neg_*.*"))

    chosen: List[Tuple[str, Path]] = []
    for tag, pool, k in [("BN", bn_imgs, 2), ("EN", en_imgs, 2), ("NEG", neg_imgs, 2)]:
        if pool:
            for p in rng.sample(pool, min(k, len(pool))):
                chosen.append((tag, p))

    if not chosen:
        return

    cols = min(3, len(chosen))
    rows = (len(chosen) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 4.2 * rows))
    axes_flat = list(axes.flat) if hasattr(axes, "flat") else [axes]

    colors = {0: (0, 220, 0), 1: (255, 140, 0)}
    for ax, (tag, img_path) in zip(axes_flat, chosen):
        img = load_image(img_path)
        h, w = img.shape[:2]
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        n_boxes = 0
        if lbl_path.exists():
            for ln in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = ln.strip().split()
                if len(parts) != 5:
                    continue
                cid = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:])
                x1 = int(round((xc - bw / 2.0) * w))
                y1 = int(round((yc - bh / 2.0) * h))
                x2 = int(round((xc + bw / 2.0) * w))
                y2 = int(round((yc + bh / 2.0) * h))
                cv2.rectangle(img, (x1, y1), (x2, y2), colors.get(cid, (0, 255, 255)), 3)
                n_boxes += 1
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(f"[{tag}] {img_path.name} ({n_boxes} box)", fontsize=9)
        ax.axis("off")

    for ax in axes_flat[len(chosen) :]:
        ax.axis("off")

    fig.suptitle("Unified YOLO Dataset Sanity Check (Green=bn_plate, Orange=en_plate)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    print(f"Saved YOLO dataset visual sanity check -> {save_path}")


def prepare_yolo_dataset(
    project_root: Union[str, Path] = ".",
    out_dir: Optional[Union[str, Path]] = None,
    neg_ratio: float = 0.15,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    en_oversample: int = 1,
    seed: int = 42,
    skip_download: bool = False,
    force_redownload: bool = False,
    clean_existing: bool = True,
    use_abs_path: bool = False,
    save_preview: bool = True,
    show_preview: bool = False,
) -> Dict[str, object]:
    """
    Build the unified bilingual YOLO dataset (`data/yolo_dataset/`) with:
      - class 0: bn_plate (from Bangladeshi localization subset)
      - class 1: en_plate (from English VOC subset)
      - negative background images (empty `.txt` files from `bn_no_plate_samples`)
      - stratified train / val / test split + `dataset.yaml` + full validation.
    """
    from src.config import init_project_dirs
    from src.data_io import download_and_organize_datasets, load_filtered_datasets, read_gt_boxes

    paths = init_project_dirs(project_root)
    if not skip_download:
        download_and_organize_datasets(paths, force_redownload=force_redownload)

    inventory = load_filtered_datasets(paths)
    bn_pos = inventory["bn_samples"]
    en_pos = inventory["en_samples"]
    bn_neg = inventory["bn_no_plate_samples"]

    if not bn_pos and not en_pos:
        raise RuntimeError(
            "No labeled images found in data/datasets/. "
            "Run without --skip-download (or populate data/datasets/ first)."
        )

    target_dir = Path(out_dir) if out_dir is not None else (paths["root"] / "data" / "yolo_dataset")
    if clean_existing and target_dir.exists():
        shutil.rmtree(target_dir)

    for split in ("train", "val", "test"):
        (target_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (target_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    # Sample negative background images relative to total positives
    total_pos = len(bn_pos) + len(en_pos)
    target_neg = min(len(bn_neg), int(round(total_pos * max(0.0, neg_ratio))))
    chosen_neg = random.Random(seed).sample(bn_neg, target_neg) if target_neg > 0 else []
    print(
        f"Building unified YOLO dataset -> {target_dir}\n"
        f"  Positives : {len(bn_pos)} Bangla (class 0) + {len(en_pos)} English (class 1) = {total_pos}\n"
        f"  Negatives : {len(chosen_neg)} / {len(bn_neg)} no-plate background images (ratio={neg_ratio:.2f})"
    )

    # Stratified split per group so val & test always contain balanced English + Negative coverage
    bn_splits = stratified_split(bn_pos, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed)
    en_splits = stratified_split(en_pos, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed + 1)
    neg_splits = stratified_split(chosen_neg, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed + 2) if chosen_neg else {
        "train": [],
        "val": [],
        "test": [],
    }

    skipped_empty = 0

    def _export_group(
        entries: Sequence[Dict[str, object]],
        split: str,
        prefix: str,
        class_id: Optional[int],
        repeat: int = 1,
    ) -> None:
        nonlocal skipped_empty
        img_dest_dir = target_dir / "images" / split
        lbl_dest_dir = target_dir / "labels" / split

        for idx, entry in enumerate(entries):
            src_img = Path(entry["image_path"])
            if class_id is None:
                yolo_lines: List[str] = []
            else:
                img_w, img_h = _get_image_size(src_img)
                boxes = read_gt_boxes(entry["ann_path"], str(entry["ann_format"]), img_w, img_h)
                yolo_lines = boxes_to_yolo_lines(boxes, class_id=class_id, img_w=img_w, img_h=img_h)
                if not yolo_lines:
                    skipped_empty += 1
                    continue

            label_text = ("\n".join(yolo_lines) + "\n") if yolo_lines else ""
            for rep in range(max(1, repeat)):
                rep_suffix = f"_dup{rep}" if rep > 0 else ""
                out_stem = f"{prefix}_{idx:05d}_{src_img.stem}{rep_suffix}"
                shutil.copy2(src_img, img_dest_dir / f"{out_stem}{src_img.suffix.lower()}")
                (lbl_dest_dir / f"{out_stem}.txt").write_text(label_text, encoding="utf-8")

    for split in ("train", "val", "test"):
        _export_group(bn_splits[split], split, prefix="bn", class_id=0, repeat=1)
        en_rep = en_oversample if split == "train" else 1
        _export_group(en_splits[split], split, prefix="en", class_id=1, repeat=en_rep)
        _export_group(neg_splits[split], split, prefix="neg", class_id=None, repeat=1)

    yaml_path = write_dataset_yaml(target_dir, use_abs_path=use_abs_path)
    stats = verify_yolo_dataset(target_dir)

    print(f"\nWrote YOLO config -> {yaml_path}")
    if skipped_empty:
        print(f"Note: skipped {skipped_empty} positive entries whose parsed boxes had zero area.")
    print("\n--- Unified YOLO Dataset Verification Summary ---")
    print(f"{'Split':<8} {'Images':>8} {'Pos Imgs':>10} {'Neg Imgs':>10} {'bn_plate':>10} {'en_plate':>10}")
    for split in ("train", "val", "test"):
        s = stats[split]
        print(
            f"{split:<8} {s['images']:>8} {s['positive_images']:>10} "
            f"{s['negative_images']:>10} {s['bn_boxes']:>10} {s['en_boxes']:>10}"
        )

    if save_preview:
        _save_preview_grid(
            target_dir,
            save_path=paths["stage_viz"] / "yolo_dataset_preview.png",
            seed=seed,
            show=show_preview,
        )

    return {
        "out_dir": target_dir,
        "yaml_path": yaml_path,
        "stats": stats,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for Step 1 YOLO dataset preparation."""
    parser = argparse.ArgumentParser(
        description="Step 1: Prepare unified bilingual YOLO dataset (bn_plate + en_plate + negative backgrounds)"
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Project root directory containing data/ (default: repository root).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output YOLO dataset directory (default: <project-root>/data/yolo_dataset).",
    )
    parser.add_argument(
        "--neg-ratio",
        type=float,
        default=0.15,
        help="Negative no-plate images as a fraction of total positive images (default: 0.15).",
    )
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Train split fraction (default: 0.70).")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split fraction (default: 0.15).")
    parser.add_argument(
        "--en-oversample",
        type=int,
        default=1,
        help="Repeat English images N times in train/ only to reduce 10:1 class imbalance (default: 1).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible splits (default: 42).")
    parser.add_argument("--skip-download", action="store_true", help="Use already downloaded local datasets only.")
    parser.add_argument("--force-redownload", action="store_true", help="Force re-download from Kaggle.")
    parser.add_argument(
        "--keep-existing",
        action="store_true",
        help="Do not delete existing output folder before exporting (default: clean rebuild).",
    )
    parser.add_argument(
        "--yaml-abs-path",
        action="store_true",
        help="Write an absolute `path:` into dataset.yaml (handy on Google Colab).",
    )
    parser.add_argument("--no-preview", action="store_true", help="Skip saving yolo_dataset_preview.png.")
    parser.add_argument("--show", action="store_true", help="Display preview grid interactively.")
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    args = build_arg_parser().parse_args(argv)
    prepare_yolo_dataset(
        project_root=args.project_root,
        out_dir=args.out_dir,
        neg_ratio=args.neg_ratio,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        en_oversample=args.en_oversample,
        seed=args.seed,
        skip_download=args.skip_download,
        force_redownload=args.force_redownload,
        clean_existing=not args.keep_existing,
        use_abs_path=args.yaml_abs_path,
        save_preview=not args.no_preview,
        show_preview=args.show,
    )


if __name__ == "__main__":
    main()
