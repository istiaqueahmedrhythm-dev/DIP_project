# Comprehensive Project Report: Bilingual English & Bengali License Plate Detection, DIP Pipeline & Automated Logger

> **How to use this document to generate slides (for Gemini Chat):**
> Attach or paste this report into Gemini and prompt: _"Using this project report, generate a clean, visually structured **14-slide** academic presentation for my Digital Image Processing (DIP) mid-term lab assessment. Keep each slide concise (3–5 short bullets max) — do **not** go overly deep into Surya OCR internals or low-level implementation details of individual stages; instead, focus clearly on **what each DIP stage does and why it is designed that way**. Note which saved visualization figure belongs on each slide, and keep `[INSERT COLAB RESULT]` placeholders highlighted where I will paste my measured Colab numbers."_

---

## 1. Executive Summary & Project Objective

- **Project Title:** Bilingual English & Bengali Vehicle License Plate Detection, Processing, and Automated Plate Number Logger
- **Course Focus:** Digital Image Processing (DIP) Lab Project — Mid-Term Assessment
- **Core Goal:** Build a transparent, single-notebook (`project.ipynb`, Google Colab–ready) **classical Digital Image Processing** pipeline capable of localizing, rectifying, enhancing, segmenting, reading, and logging both **Bangladeshi Bangla (BRTA)** and **English** vehicle license plates from static images—laying the foundation for a **real-time camera + YOLO (localization & character OCR)** system in the final phase.
- **Key Pedagogical Philosophy:** Rather than treating Automatic License Plate Recognition (ALPR) as an opaque deep-learning black box, every intermediate DIP stage is implemented explicitly, visualized side-by-side, and evaluated quantitatively on ground-truth localization IoU and controlled synthetic tilt recovery.

### Why Bilingual (Bangladeshi Bangla + English) Plates Are a Distinct DIP Problem

| Feature                     | English Plates (Standard / UK / Intl.)                                 | Bangladeshi Bangla Plates (BRTA Standard)                                                                                                                                  |
| :-------------------------- | :--------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Layout**                  | Typically **1-line** (`AB12 CDE`)                                      | Typically **2-line** (Top: `ঢাকা মেট্রো-গ`, Bottom: `১২-৩৪৫৬`)                                                                                                             |
| **Aspect Ratio (`w / h`)**  | Wide (`≈ 2.2 – 5.8`)                                                   | Compact (`≈ 1.2 – 2.8`)                                                                                                                                                    |
| **Script Topology**         | Disconnected Latin letters & digits                                    | Connected top horizontal **Matra** stroke on Line 1 + small vowel signs (_kar_), dots & hyphen                                                                             |
| **Plate Colors & Polarity** | White or yellow background with dark text (occasionally light-on-dark) | White (private) or green (commercial/CNG) background with dark text                                                                                                        |
| **DIP Implication**         | Single wide horizontal closing kernel & individual character slicing   | Requires **vertical-bridging morphology**, **2-line projection splitting**, **Matra-aware word grouping** on Line 1, and gentle interior cleaning so Bengali marks survive |

---

## 2. Datasets, Authors & Data Engineering

### Primary Datasets Used

1. **Bangladeshi License Plate Recognition Dataset (Bangla — Localization + Character Recognition)**
   - **Authors:** Syed Nahin Hossain & Md. Zahim Hassan (Khulna University of Engineering & Technology — KUET)
   - **Kaggle Handle:** `syednahinhossain/bangladeshi-license-plate-recognition-dataset`
   - **Contents:** Two sub-tasks originating from KUET Bangladeshi ALPR research:
     - _Plate Localization subset:_ ~6,517 real-world vehicle images (~4,722 annotated with whole-plate bounding boxes, ~1,795 unlabeled/no-plate background shots — filtered out for the mid-term DIP pipeline via `_has_valid_label()` and preserved in `bn_no_plate_samples` to be re-added later as negative background examples for YOLO).
     - _Character Recognition subset:_ ~4,061 cropped plate images covering 27 Bangladeshi character/region classes (digits `০–৯`, class letters, and metro/district labels like Dhaka, Chattogram, Khulna, Jashore) — kept separated in `data/datasets/bengali_ocr_crops/` for future custom YOLO/CRNN OCR training.
2. **Car License Plate Detection (English — Pascal VOC `.xml` format)**
   - **Author:** Andrew Maranhão
   - **Kaggle Handle:** `andrewmvd/car-plate-detection`
   - **Contents:** 433 vehicle images with Pascal VOC XML plate bounding boxes.
3. _(Note on Future Datasets)_ Plan to curate higher-diversity real-world Bangladeshi datasets, locally captured smartphone photos of **Bangladeshi English plates** (`data/demo_samples/english/`), and **synthetic generated Bangla plate datasets** (e.g., `zabir-nabil/bangla-synthetic-license-plates`) for controlled DIP evaluation and custom OCR model training.

### Data Ingestion & Evaluation Infrastructure

- **Single-Notebook Architecture (`project.ipynb`):** All 33 cells (17 code cells) are 100% self-contained for Google Colab (**T4 GPU** recommended for Surya OCR) with optional Google Drive persistence (`USE_GOOGLE_DRIVE = True`) and zero duplicated external `.py` files to drift out of sync.
- **Smart Multi-Subset & Auto-Format Ingestion:** `_find_subset_roots()` prints the downloaded Kaggle folder tree and automatically separates full-vehicle localization photos (`data/datasets/bengali_plates/`) from cropped character-recognition subsets (`data/datasets/bengali_ocr_crops/`) so Stage 2 never mixes cropped plates with full scenes. `_copy_paired_dataset()` and `load_dataset_entries(..., ann_format="auto")` auto-detect both **Pascal VOC `.xml`** and **YOLO `.txt`** annotations.
- **Unified Annotation Parser & Unicode Safety:** `read_gt_boxes()` unifies standard 5-value YOLO boxes, YOLO polygon/OBB vertices, and Pascal VOC XML boxes (with whole-plate vs. character-union fallback) into `(x1, y1, x2, y2)` pixel coordinates for consistent **IoU** scoring. `load_image()` and `save_image()` use `np.fromfile` / `cv2.imdecode` / `cv2.imencode` to prevent Windows Unicode filename bugs.
- **Mid-Term Plate-Only Filtering (Preserve Negatives for YOLO):** Section 3 applies `_has_valid_label()` to retain only images containing at least one valid plate bounding box (`bn_samples`, `en_samples`) so every mid-term walkthrough, Stage 2 benchmark, and end-to-end demo runs strictly on images with visible plates. The ~28% excluded no-plate images are **not deleted** — they remain on disk and in `bn_no_plate_samples` so they can be **re-included as negative background examples (~10–25% of training data) during final-phase YOLO training** to suppress false positives on empty roads, grilles, and street signs.
- **Independent Sample Selection & Unbiased Evaluation:** Walkthrough sections expose separate Bengali and English selectors (`BN_SAMPLE_IDX`, `EN_SAMPLE_IDX`, plus optional exact-filename pins `BN_FILENAME`, `EN_FILENAME`) via `pick_sample()`. Stage 2 benchmarks and end-to-end demos draw random samples via `random.Random(seed=42).sample(...)` instead of taking the first `N` alphabetical filenames—eliminating camera-session ordering bias while remaining 100% reproducible.

---

## 3. End-to-End System Architecture

```text
Input Vehicle Image (BGR)
   │
   ▼
[Stage 1: Spatial Pre-processing]
   Resize (w=800, track scale) → Grayscale → Auto-Gamma LUT → Bilateral Denoise → CLAHE → (Unsharp Mask)
   │
   ▼
[Stage 2: Classical DIP Plate Localization]
   Morphological Black-Hat (15×5) → Sobel |Gx| → Blur + Otsu
   → Dual-Kernel Closing (Wide 21×5 for 1-line EN  ||  Compact 15×5 + 7×11 for 2-line BN)
   → Contour & Geometric Filters → 5-Cue DIP Scoring → NMS → Original-Res Padded Crop (5%)
   │
   ▼
[Stage 3: Geometric Rectification (Deskew & Warp)]
   Standardize Height (160 px) → Canny Edges
   → Method A: 4-Corner Perspective Homography (approxPolyDP + warpPerspective)
   → Fallback Method B1: Length-Weighted Hough Line Skew (|θ| ≤ 25°)
   → Fallback Method B2: Horizontal Projection Profile Variance Sweep
   → Border-Replicate Affine Deskew (warpAffine)
   │
   ▼
[Stage 4: Polarity, Shadow Removal, Binarization & Cleaning]
   Auto Polarity Detection (dark-on-light vs. light-on-dark)
   → Morphological Background Division Shadow Removal (31×31 ellipse closing)
   → Otsu vs. Adaptive Gaussian vs. Sauvola (wide window 25–51 px, k=0.15)
   → Border-Aware Connected Component Cleaning (removes frames/bolts, keeps Bengali marks)
   │
   ▼
[Stage 5: Projection Profiles & Script-Aware Segmentation]
   Horizontal Projection H(y) → Automatic 1-Line (EN) vs. 2-Line (BN) Valley Split
   → Bengali Matra Peak Detection (top 45% of Line 1)
   → Vertical Projection V(x) + CC Grouping ('word' mode on BN Line 1, 'char' mode on digits & EN)
   │
   ▼
[Stage 6: Bilingual Recognition (Surya OCR) & Automated Plate Logger]
   Dark-on-Light White-Padded DIP Variants → Surya OCR (v1 PyTorch, native BN + EN)
   → HTML Strip + Top-to-Bottom / Left-to-Right Reading-Order Sort → Script & Regex Cleanup
   → UTF-8-SIG Excel-Safe CSV Logger (logs/plate_log.csv) with crop_source & deduplication
```

---

## 4. Detailed Stage-by-Stage Methodology, Formulas & Logic

### Stage 1: Spatial-Domain Image Pre-processing (Notebook Sections 4–5)

- **Aspect-Preserving Resizing (`target_width=800`):** Standardizes pixel scale so downstream spatial and morphological kernels behave consistently across varied resolutions. Uses `INTER_AREA` when shrinking (avoids aliasing) and `INTER_CUBIC` when enlarging, tracking `scale` to project predicted boxes back to original pixel coordinates.
- **Color Space Conversion (BGR → Grayscale):** Collapses 3 color channels to luminance intensity since edges, gradients, and text strokes depend on brightness contrast, cutting compute by 3×.
- **Auto-Gamma / Power-Law Transformation via 256-Entry LUT:**
  $$s = 255 \cdot \left(\frac{r}{255}\right)^{1/\gamma}$$
  `auto_gamma_value()` estimates $\gamma \in [0.5, 2.2]$ from mean intensity to nudge dark or overexposed images toward mid-gray (`128`), evaluated instantaneously via `cv2.LUT`.
- **Edge-Preserving Spatial Denoising (Bilateral vs. Gaussian vs. Median):**
  - Denoising precedes contrast enhancement so sensor noise is never amplified by CLAHE.
  - **Bilateral Filtering** weights neighbors by spatial proximity ($\sigma_s$) AND intensity similarity ($\sigma_r$), smoothing noisy flat car panels and road texture while keeping sharp letter edges—benchmarked visually against Gaussian (blurs character strokes) and Median (erodes thin Bengali curves).
- **Local Contrast Enhancement (CLAHE vs. Global HE):**
  - **CLAHE** (`clip_limit=2.0`, `8×8` tiles) enhances local plate contrast without blowing out bright skies or flat backgrounds, demonstrated side-by-side against Global Histogram Equalization with intensity histograms.
- **Unsharp Masking & Laplacian Variance Sharpness:**
  $$g(x,y) = f(x,y) + k \cdot \big(f(x,y) - f_{\text{blur}}(x,y)\big)$$
  Laplacian variance ($\text{Var}(\nabla^2 I)$) objectively quantifies focus sharpness (used in Stage 1 diagnostics and later for real-time sharp-frame gating).
- **Saved Figures:** `stage1_{lang}_pipeline.png`, `stage1_{lang}_denoise_comparison.png`, `stage1_{lang}_clahe_comparison.png`.

---

### Stage 2: Classical DIP License Plate Localization (Notebook Sections 6–8)

- **Input Choice:** Takes `clahe` grayscale (before unsharp masking) so background gravel/foliage is not over-sharpened before edge detection.
- **Morphological Black-Hat (`15×5` rectangle):**
  $$\text{BlackHat}(I) = (I \bullet B) - I$$
  Fills dark character strokes inside lighter plate backgrounds and subtracts the original, suppressing dark car bodies and tires while highlighting text. _(Optional `include_tophat=True` toggle available for rare white-on-black plates)._
- **Sobel Horizontal Gradient ($|G_x|$):**
  $$|G_x| = \left|\frac{\partial I_{\text{blackhat}}}{\partial x}\right|$$
  Emphasizes dense vertical strokes of letters/digits while ignoring horizontal bumpers and road lines.
- **Gaussian Smoothing (`5×5`) + Otsu Thresholding:** Automatically computes optimal threshold $T^*$ separating high-gradient text regions from background.
- **Dual-Kernel Morphological Closing & Opening (Bilingual Localization Innovation):**
  - **Wide Pass (`21×5` Close → `3×3` Open → Dilate):** Merges 1-line English characters (`w/h ∈ [1.8, 6.0]`).
  - **Compact Pass (`15×5` Horizontal Close → `7×11` Vertical-Bridge Close → `5×5` Open):** Bridges the narrow gap between Line 1 (`ঢাকা মেট্রো-গ`) and Line 2 (`১২-৩৪৫৬`) so 2-line Bangladeshi plates merge into one unified rectangular blob (`w/h ∈ [1.15, 3.6]`).
  - Contours are extracted independently on each mask so wide bumper clutter never swallows a clean 2-line plate blob.
- **Geometric Filtering & 5-Cue DIP Scoring + NMS:**
  - Filters by physical width/height, area ratio (`0.12%–25%`), aspect ratio, and rectangularity (`extent ≥ 0.35`).
  - Scores surviving candidates in `[0, 1]` using 5 interpretable DIP cues:
    1. **Horizontal Intensity Transitions (35%):** Dark↔light transitions across 5 horizontal scanlines through the middle 60% (plates have ~8–28 alternating character strokes; bumpers/headlights have 0–4).
    2. **Vertical Edge Density (25%):** Active gradient fill ratio (ideal 12%–55%).
    3. **Local Contrast Std-Dev (20%):** Strong dark-vs-light intensity variance.
    4. **Rectangularity / Extent (15%).**
    5. **Spatial Prior (5%):** Mild penalty for boxes in the top 12% sky strip.
  - **Non-Maximum Suppression (`IoU = 0.45`)** deduplicates overlaps across both passes.
- **Original-Resolution Padded Cropping:** Maps winning coordinates back via `1 / scale` and crops directly from the **original full-resolution BGR image** with 5% padding.
- **Benchmark Protocol:** Evaluates **Top-1 Accuracy (`IoU ≥ 0.5` & `≥ 0.3`)**, **Top-5 Candidate Recall (`IoU ≥ 0.5`)** (separating morphology misses from heuristic ranking errors), Mean IoU, runtime (`ms/img`), and a **2 Best Hits vs. 2 Failure Cases** plot on a `seed=42` random sample (`N=50`).
- **Saved Figures:** `stage2_{lang}_localization.png`, `stage2_{lang}_hits_vs_failures.png`.

---

### Stage 3: Geometric Rectification / Deskewing (Notebook Sections 9–10)

- **Height Standardization (`target_height=160`):** Upscales tiny distant plate crops via `INTER_CUBIC` so Canny edges and Hough lines have reliable pixel resolution.
- **Method A — 4-Corner Perspective Homography (`try_perspective_warp`):** Canny edges + `3×3` close → largest convex 4-corner polygon (`approxPolyDP`, ≥ 35% area, non-degenerate edge & aspect ratios) → orders `(TL, TR, BR, BL)` → `getPerspectiveTransform` + `warpPerspective` to correct 3D perspective keystone tilt.
- **Method B1 — Length-Weighted Probabilistic Hough Line Skew (`estimate_skew_hough`):** Detects near-horizontal segments (`|θ| ≤ 25°`) via `cv2.HoughLinesP` and takes the **length-weighted median angle** (leveraging both plate edges and the horizontal **Bengali Matra** headline).
- **Method B2 — Projection Profile Variance Sweep (`estimate_skew_projection`):** Fallback when Hough finds `< 2` lines: sweeps $\theta \in [-15^\circ, +15^\circ]$ and picks the angle maximizing horizontal row-sum variance.
- **Border-Safe Affine Deskew (`rotate_plate_affine`):** Rotates via `cv2.getRotationMatrix2D` + `cv2.warpAffine` only if `|θ| ≥ 0.8°`, using `BORDER_REPLICATE` so black rotation corners never confuse Stage 4 binarization.
- **Controlled Synthetic Tilt Validation:** Artificially tilts a clean plate by `+12.0°` and `-10.0°` and reports exact recovery error $|\theta_{\text{est}} - \theta_{\text{true}}|$.
- **Saved Figures:** `stage3_{lang}_rectification.png`, `stage3_{lang}_synthetic_tilt_test.png`.

---

### Stages 4–5: Polarity, Shadow Removal, Binarization & Projection Segmentation (Notebook Sections 11–12)

- **Automatic Polarity Detection (`detect_plate_polarity`):** Compares outer border median intensity against Otsu bright-pixel ratio. Automatically inverts light-on-dark plates (`255 - gray`) so downstream Stage 4 operations uniformly process dark text on bright background.
- **Morphological Shadow Removal (`normalize_illumination`):** Estimates uneven background illumination via a `31×31` elliptical Morphological Closing and divides grayscale by it:
  $$I_{\text{norm}} = \text{clip}\!\left(\frac{I_{\text{smooth}}}{I_{\text{bg}} + 1} \times 255,\; 0,\; 255\right)$$
- **Multi-Method Binarization (`binarize_plate`):** Generates inverted binary maps (white text `255` on black `0`) for **Otsu Global**, **Adaptive Gaussian**, and **Sauvola Local Thresholding**:
  $$T(x,y) = \mu(x,y)\left[1 + k\left(\frac{\sigma(x,y)}{R} - 1\right)\right]$$
  Uses a wide window (`25–51 px`, $k=0.15$) so thick strokes at `160 px` height do not hollow out.
- **Border-Aware Connected Component Cleaning (`clean_plate_binary`):** Avoids destructive opening and separates **edge-touching components** (strictly removes plate frames, border bars, and mounting bolts) from **interior components** (relaxed `min_area = 0.05%`, `min_h = 4%`) so delicate **Bengali vowel signs (_kar_), dots, and hyphens (`১২-৩৪৫৬`) survive**.
- **Horizontal Projection Profile & Automatic 1-Line vs. 2-Line Split (`segment_lines_horizontal`):** Smoothed $H(y) = \sum_x B(y,x)$ detects a deep middle valley (`< 28%` of max) flanked by two text peaks (`≥ 35%`), automatically classifying **`2-line` (Bangla)** vs. **`1-line` (English)** without ML.
- **Bengali Matra Detection (`detect_matra_row`):** Finds the dominant horizontal density peak in the top 45% of Line 1—visually explaining why Line 1 characters stay connected under the Matra.
- **Script-Aware Vertical Projection & Token Segmentation (`segment_tokens_from_line`):**
  - **Bangla Line 1 (`mode="word"`):** Groups closely spaced components into intact Bengali words (`ঢাকা`, `মেট্রো`, `গ`).
  - **Bangla Line 2 digits & 1-line English (`mode="char"`):** Isolates individual characters/digits sorted left-to-right (preserving hyphens with `min_h = 10%`).
- **Saved Figures:** `stage4_{lang}_binarization.png`, `stage5_{lang}_segmentation.png`.

---

### Stage 6: Bilingual Recognition (Surya OCR) & Automated Plate Logger (Notebook Sections 13–14)

- **Why Surya OCR (`surya-ocr>=0.15.0,<0.18.0`) Instead of EasyOCR / Tesseract / Standard PaddleOCR:**
  - **EasyOCR & Tesseract** frequently drop Bengali vowel signs (_kar_) and misread conjuncts (_juktakkhor_) on embossed plate fonts; **standard PaddleOCR** does not ship a built-in `lang="bn"` model out of the box.
  - **Surya OCR** uses a modern multilingual Transformer/VLM recognizer with native Bengali + English support, handling complex Bengali diacritics and two-line layouts significantly better.
  - **Colab Engineering Detail:** Pinned to pure-PyTorch **v1 (`>=0.15.0,<0.18.0`)** (`FoundationPredictor` + `RecognitionPredictor` + `DetectionPredictor`) so it runs natively on Colab T4 GPUs without Surya v2's external `vllm`/`llama-server` requirement (while keeping a v2 `SuryaInferenceManager` fallback).
- **OCR-Ready DIP Variants & Reading Order:** Converts dark-on-light white-padded variants (`dip_normalized` & `dip_binary_clean`, `16 px` border) to PIL RGB, runs Surya detection + recognition, strips any HTML tags Surya emits on bold strokes (`re.sub(r"<[^>]+>", " ", ...)`), sorts text lines top-to-bottom & left-to-right (preserving _Metro → Digits_ order), classifies script (`BN`/`EN`/`MIXED`), cleans punctuation, and validates format.
- **Honest End-to-End Pipeline & Excel-Safe Logger (`PlateLogger` → `logs/plate_log.csv`):**
  - Defaults to **`use_gt_fallback=False`** so reported end-to-end results honestly reflect Stage 2 performance.
  - Logs explicit **`crop_source`** alongside timestamp, image name, dataset, layout, script, plate number, confidence, format validity, OCR variant, and crop path using **`encoding="utf-8-sig"`** (renders Bengali cleanly in Microsoft Excel), with duplicate suppression and a real-time `cooldown_seconds` hook.
- **Saved Figure:** `stage6_end_to_end_summary.png`.

---

## 5. Mapping to Digital Image Processing Course Concepts

| DIP Course Chapter              | Exact Implementation in `project.ipynb`                                                                                                                                         |
| :------------------------------ | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --- | ----------------------------------------- |
| **Point Operations & LUTs**     | Grayscale, Power-Law Auto-Gamma via 256-entry LUT (Sec. 4), Auto-Polarity Inversion (Sec. 11)                                                                                   |
| **Histogram Processing**        | Global Histogram Equalization vs. CLAHE + intensity histograms (Sec. 4–5)                                                                                                       |
| **Spatial Filtering**           | Gaussian vs. Median vs. Bilateral denoising, Unsharp Masking, Laplacian variance sharpness (Sec. 4–5)                                                                           |
| **Edge & Gradient Operators**   | Sobel vertical-stroke gradient $                                                                                                                                                | G_x | $ (Sec. 6), Canny edge detection (Sec. 9) |
| **Mathematical Morphology**     | Black-Hat (`15×5`), Dual-Kernel Closing (Wide `21×5` + Compact `15×5`/`7×11`), Opening, Dilation (Sec. 6), Morphological Background Division (`31×31` ellipse closing, Sec. 11) |
| **Geometric Transformations**   | 4-Point Projective Homography (`warpPerspective`), Probabilistic Hough Lines (`HoughLinesP`), Affine Deskew (`warpAffine`, Sec. 9–10)                                           |
| **Thresholding & Segmentation** | Otsu vs. Adaptive Gaussian vs. Sauvola Local Thresholding, Connected Component Labeling (CCL), Horizontal/Vertical Projection Profiles, Matra detection (Sec. 11–12)            |

---

## 6. Experimental Results Placeholders (Fill After Running on Google Colab)

> **Before presenting:** Run `project.ipynb` top-to-bottom on Google Colab (T4 GPU) and replace every `[INSERT COLAB RESULT]` slot below with your actual measured numbers!

### A. Stage 2 Classical DIP Localization Benchmark (`N=50` random sample, `seed=42`)

| Dataset                      | Top-1 (IoU ≥ 0.5) | Top-1 (IoU ≥ 0.3) | Top-5 Recall (IoU ≥ 0.5) | Mean Top-1 IoU |  Avg ms/img   |
| :--------------------------- | :---------------: | :---------------: | :----------------------: | :------------: | :-----------: |
| Bangladeshi Bangla (KUET GT) |   `[INSERT %]`    |   `[INSERT %]`    |       `[INSERT %]`       |   `[INSERT]`   | `[INSERT ms]` |
| English (VOC GT)             |   `[INSERT %]`    |   `[INSERT %]`    |       `[INSERT %]`       |   `[INSERT]`   | `[INSERT ms]` |

### B. Stage 3 Synthetic Tilt Recovery Validation

| Plate        | True Tilt | Estimated Angle |  Abs Error   |         Method         |
| :----------- | :-------: | :-------------: | :----------: | :--------------------: |
| Sample Plate | `+12.0°`  |  `[INSERT °]`   | `[INSERT °]` | `[Hough / Projection]` |
| Sample Plate | `-10.0°`  |  `[INSERT °]`   | `[INSERT °]` | `[Hough / Projection]` |

### C. Stage 6 End-to-End Live Log Sample (`logs/plate_log.csv`, `use_gt_fallback=False`)

| Image      | Dataset |  Layout  | Script | Recognized Plate | Confidence |  Format Valid  |
| :--------- | :-----: | :------: | :----: | :--------------- | :--------: | :------------: |
| `[INSERT]` | Bengali | `2-line` |  `BN`  | `[INSERT PLATE]` | `[INSERT]` | `[True/False]` |
| `[INSERT]` | English | `1-line` |  `EN`  | `[INSERT PLATE]` | `[INSERT]` | `[True/False]` |

---

## 7. Honest Criticisms, Limitations & Known Trade-Offs

1. **Classical Localization Fragility in Cluttered Scenes:** Pure morphological + contour localization relies on hand-tuned kernels (`15×5`, `21×5`, `7×11`) and heuristic scoring weights (`0.35 / 0.25 / 0.20 / 0.15 / 0.05`). Car grilles, stickers, headlights, steep camera angles, and distant vehicles still cause misses—explicitly exposed by our Top-1 IoU vs. Top-5 Recall gap and failure-case grid.
2. **Untuned Parameters Without a Separate Validation Split:** Current Stage 2 parameters are DIP design priors rather than tuned on a dedicated dev split held separate from the reported test sample.
3. **Stage 5 Segmentation Is Decoupled from Stage 6 OCR:** Stage 5 extracts individual characters and Bengali word tokens for DIP analysis, whereas Stage 6 passes the full DIP-cleaned plate to Surya OCR. Wiring a classical classifier (HOG + SVM or Template Matching) directly onto Stage 5's segmented digits remains a planned DIP extension.
4. **4-Corner Perspective Heuristic Risk:** `try_perspective_warp()` depends on Canny + `approxPolyDP` finding the outer plate boundary; on borderless/dirty crops, an inner contour can occasionally trigger an overly tight warp instead of falling back to Hough deskew.
5. **General-Purpose OCR Speed & Font Domain Gap:** While **Surya OCR** is much stronger on Bengali script than EasyOCR or Tesseract, it is a heavy Transformer/VLM model (too slow for 30 FPS real-time video) and is trained on general printed Bengali rather than exclusively embossed BRTA plate fonts.
6. **Dataset Quality & Local Coverage Gaps:**
   - ~28% (~1,795 images) of the KUET localization subset have no plate annotations; we filter these out for mid-term classical DIP evaluation (keeping them preserved in `bn_no_plate_samples` to re-add as negative background examples for YOLO training). In addition, real-world street datasets still lack broad coverage of **Bangladeshi English plates** (since `andrewmvd/car-plate-detection` consists mostly of international English plates).
   - Looking for higher-quality, cleaner, and **synthetic generated Bangladeshi datasets** is a key next priority.
7. **Scope Focus (Spatial & Geometric DIP):** The current mid-term model focuses on spatial-domain filtering, morphology, geometry, thresholding, and projection segmentation; frequency-domain motion deblurring (2D FFT / Wiener) and HSV color filtering remain optional future extensions.

---

## 8. Planned Improvements & Future Work (Final Real-Time System)

### Short-Term Improvements (Post–Mid-Term / Final Evaluation)

- **Ground-Truth Text Labeling & 5-Step DIP Ablation:** Hand-label or pull ground-truth text strings (from OCR-labeled / synthetic datasets) to run a full **5-step incremental DIP ablation** (`S0_raw` → `S1_upscale_pad` → `S2_+deskew` → `S3_+shadow_norm` → `S4_+binarized_clean`) with true **Exact Match (%)** and **Character Error Rate (CER %)**.
- **Curate Better Real-World & Synthetic Generated Datasets:** Search for cleaner multi-region Bangladeshi datasets, generate controlled **synthetic Bangla & English plates** (e.g., `zabir-nabil/bangla-synthetic-license-plates`) with exact ground-truth labels for rigorous blur/tilt/OCR testing, and add 15–30 smartphone photos of real **Bangladeshi English plates**.
- **Validation-Split Parameter Tuning:** Tune Stage 2 morphological kernels and 5-cue weights on a small dev set separate from the final test set.
- **Classical Digit Classifier Add-on:** Optionally add a classical **HOG + SVM** or **Template Matching** recognizer on Stage 5's segmented bottom-line digits (`০–৯` / `0–9`) for pure-DIP recognition credit.

### Final Project Roadmap: Real-Time Camera + YOLO (Localization & OCR)

Because Stages 1–6 are modular inside `project.ipynb`, upgrading to a real-time camera system builds cleanly on top of the mid-term foundation:

1. **Replace Stage 2 Localization with Fine-Tuned YOLOv8n / YOLOv11n (or YOLO-OBB):**
   - Train a 2-class plate detector (`0: bn_plate`, `1: en_plate`) on combined Bangla + English + synthetic datasets — **explicitly re-adding the ~28% excluded no-plate background images (`bn_no_plate_samples`)** (~10–25% negative ratio) so YOLO learns to reject empty roads, bumpers, grilles, and signs without firing false positives — and benchmark head-to-head against Section 8's Classical DIP IoU table.
2. **Upgrade Stage 6 Recognition to Custom YOLO Character Detection / CRNN + CTC:**
   - Replace heavy general-purpose Surya OCR with a fast, domain-specific **2nd-stage YOLO character/token detector** (or lightweight **CRNN + CTC recognizer**) trained directly on the KUET Character Recognition subset (`data/datasets/bengali_ocr_crops/`, 27+ classes) and synthetic plates!
   - Add a **BRTA Rule-Based Post-Correction Layer**: fuzzy-match Line 1 against the finite list of Bangladeshi metro/district names (`difflib.get_close_matches`) and enforce `XX-XXXX` Bengali digits on Line 2.
3. **Real-Time Live Stream, Tracking & Deduplicated Logging:**
   - Capture live video via `cv2.VideoCapture` + **ByteTrack (`model.track()`)** at 15–30 FPS for persistent per-vehicle `track_id`s.
   - Gate blurry frames with Stage 1's **Laplacian Variance (`compute_sharpness()`)** and run Stages 3–6 asynchronously on the sharpest crops per track.
   - Apply **multi-frame temporal majority voting** across 5–10 frames per vehicle before committing exactly one confirmed plate entry via `PlateLogger(cooldown_seconds=60)`.

---

## 9. Suggested 14-Slide Presentation Outline (For Gemini Slide Generator)

> **Slide Style Guidance:** Keep every stage slide high-level and presentation-friendly—avoid code-level minutiae or deep Surya OCR architecture details, and emphasize **why** each DIP choice was made.

1. **Slide 1 — Title Slide:** Bilingual English & Bengali License Plate Detection, DIP Pipeline & Logger (Course, Student Name/ID, Instructor, Date).
2. **Slide 2 — Problem Statement & Bilingual Motivation:** Why Bangladeshi ALPR is uniquely challenging (2-line Bangla + connected Matra + white/green plates vs. 1-line English) and why we build a transparent classical DIP mid-term model before adding real-time YOLO later.
3. **Slide 3 — Datasets & Evaluation Protocol:** KUET Bangla Dataset (_Syed Nahin Hossain & Md. Zahim Hassan_) + English VOC Dataset (_Andrew Maranhão_) — _why_ we separate localization vs. OCR subsets, filter out ~28% no-plate images for clean mid-term DIP testing (while preserving them as negative background samples for YOLO later), unify YOLO/VOC boxes, and sample randomly (`seed=42`).
4. **Slide 4 — End-to-End System Architecture:** High-level flowchart (Raw Vehicle Photo → Stages 1–6 → `logs/plate_log.csv`) in a single self-contained Google Colab notebook.
5. **Slide 5 — Stage 1: Spatial Pre-processing (_Why This Order?_):** Resize (`w=800`) so fixed DIP kernels behave consistently; Auto-Gamma corrects dark/glare lighting; **Bilateral denoising runs before CLAHE** so contrast enhancement sharpens plate text without amplifying noise _(Insert `stage1_bengali_pipeline.png` & `stage1_bengali_clahe_comparison.png`)_.
6. **Slide 6 — Stage 2: Classical DIP Localization (_Why Dual-Kernel Morphology?_):** Black-Hat isolates dark letters on bright plates; Sobel $|G_x|$ targets vertical character strokes over horizontal bumpers; **Wide vs. Compact dual closing** handles both 1-line English and 2-line Bangla layouts; multi-cue scoring rejects grilles/headlights _(Insert `stage2_bengali_localization.png`)_.
7. **Slide 7 — Stage 2 Benchmark & Failure Case Analysis:** Top-1 IoU vs. Top-5 Recall (`N=50`) + Best Hits vs. Failure Cases — showing _why_ classical contours struggle in cluttered scenes and motivating YOLO for the final phase _(Insert `stage2_bengali_hits_vs_failures.png`)_.
8. **Slide 8 — Stage 3: Geometric Rectification (_Why Deskew Before Thresholding?_):** Height standardization for stable edges; 4-Corner Homography with Hough Lines (leveraging plate borders & Bengali Matra) and Projection Variance fallback; `BORDER_REPLICATE` avoids fake dark borders; Synthetic `+12°/-10°` tilt proof _(Insert `stage3_bengali_rectification.png` & `stage3_bengali_synthetic_tilt_test.png`)_.
9. **Slide 9 — Stage 4: Polarity, Shadow Removal & Cleaning (_Why Not Plain Otsu?_):** Auto-polarity handles light-on-dark plates; Morphological Background Division removes partial cast shadows; wide-window Sauvola avoids hollowing thick strokes; border-aware CC cleaning removes frames/bolts while preserving small Bengali marks _(Insert `stage4_bengali_binarization.png`)_.
10. **Slide 10 — Stage 5: Projection Profiles & Script-Aware Segmentation (_Why Word vs. Char Mode?_):** Horizontal Projection $H(y)$ separates 2-line Bangla from 1-line English without ML; Bengali **Matra** connects Line 1 characters (explaining _why_ Line 1 uses word grouping while Line 2 digits & English plates use character slicing) _(Insert `stage5_bengali_segmentation.png` & `stage5_english_segmentation.png`)_.
11. **Slide 11 — Stage 6: Bilingual Recognition (Surya OCR) & Plate Logger (_High-Level_):** _Why_ Surya OCR is used at mid-term (stronger native Bengali diacritic support than EasyOCR/Tesseract) with white-padded dark-on-light DIP crops, honest `use_gt_fallback=False` demo, and Excel-safe UTF-8-SIG `logs/plate_log.csv` _(Insert `stage6_end_to_end_summary.png`)_.
12. **Slide 12 — DIP Course Concepts Summary:** Clean one-glance table mapping textbook DIP concepts (Point Ops, Histograms, Spatial Filters, Morphology, Edges, Geometry, Thresholding & Segmentation) to our pipeline stages.
13. **Slide 13 — Limitations & Critical Self-Evaluation:** Classical localization sensitivity in clutter, untuned heuristics, decoupled Stage 5/6, Surya speed vs. real-time video, and dataset gaps (Bangladeshi English plates & synthetic data).
14. **Slide 14 — Future Work & Real-Time YOLO + CRNN Roadmap:** Better real-world & synthetic generated datasets, fine-tuned YOLOv8n localization (**re-adding the excluded no-plate background images** to cut false positives), **custom YOLO/CRNN Bangla OCR + BRTA post-correction**, ByteTrack live camera tracking, Laplacian sharpness gating, temporal majority voting, and Q&A.
