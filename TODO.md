# Project TODO & Future Work Roadmap

This checklist tracks remaining mid-term wrap-up items and planned post–mid-term upgrades to evolve the classical DIP pipeline in `project.ipynb` into a complete real-time bilingual (Bangladeshi Bangla + English) ALPR & automated logging system.

---

## Phase 1: Mid-Term Wrap-Up (Before Submission & Presentation)

- [ ] **Run `project.ipynb` end-to-end on Google Colab (T4 GPU):** Verify all 17 code cells execute cleanly and save all visual outputs under `data/outputs/stage_visualizations/` and `logs/plate_log.csv`.
- [ ] **Select clean showcase vehicles:** Set `BN_SAMPLE_IDX` / `EN_SAMPLE_IDX` (or exact filenames `BN_FILENAME` / `EN_FILENAME`) in Section 3 or Section 5 to highlight clear Bengali (2-line) and English (1-line) vehicles for presentation figures.
- [ ] **Fill in measured Colab metrics in `PROJECT_REPORT.md` (Section 6):**
  - [ ] Stage 2 Classical DIP Localization table (`Top-1 IoU ≥ 0.5`, `Top-1 IoU ≥ 0.3`, `Top-5 Recall`, `Mean IoU`, `Avg ms/img`).
  - [ ] Stage 3 Synthetic Tilt Recovery error (`+12.0°` and `-10.0°`).
  - [ ] Stage 6 End-to-End `logs/plate_log.csv` sample rows (`use_gt_fallback=False`).
- [ ] **Generate the 14-slide mid-term deck:** Attach `PROJECT_REPORT.md` in Gemini Chat using its header prompt and insert the saved `stage1`–`stage6` figures onto their designated slides.

---

## Phase 2: Dataset Curation, Filtering & Ground-Truth Labels

- [ ] **Re-add excluded no-plate background images for YOLO training:** Re-include the ~28% (~1,795) unlabeled/no-plate images preserved in `bn_no_plate_samples` (and `data/datasets/bengali_plates/images/`) at a ~10–25% background ratio when training YOLOv8/YOLOv11 so the detector learns *not* to fire false positives on empty roads, car grilles, bumpers, or street signs.
- [ ] **Find higher-quality, multi-region Bangladeshi Bangla plate datasets:** Expand beyond the KUET localization subset with cleaner, more diverse real-world lighting, angle, and district coverage (Dhaka, Chattogram, Khulna, Sylhet, Rajshahi, etc.).
- [ ] **Collect local Bangladeshi English plate samples:** Capture 15–30 real smartphone photos of Bangladeshi English plates and store them in `data/demo_samples/english/` to bridge the domain gap with the international `andrewmvd/car-plate-detection` dataset.
- [ ] **Add synthetic generated Bangla & English plate datasets:** Integrate or generate synthetic plates (e.g., `zabir-nabil/bangla-synthetic-license-plates` or a custom BRTA font generator) with exact ground-truth bounding boxes and text strings for controlled blur, tilt, shadow, and OCR experiments.
- [ ] **Create ground-truth plate text CSV (`data/labels/plate_text_gt.csv`):** Hand-label 30+ real cropped plates (or extract text ground truth from OCR-labeled / synthetic sets) so end-to-end recognition can be scored quantitatively.
- [ ] **Build dedicated Train / Validation (Dev) / Test splits:** Hold out a fixed validation split for tuning classical DIP parameters and YOLO hyperparameters so reported test metrics remain completely unbiased.

---

## Phase 3: Classical DIP Improvements & Quantitative Ablation

- [ ] **Re-add & run the 5-step incremental DIP OCR ablation study:** Compare `S0_raw` → `S1_upscale_pad` → `S2_+deskew` → `S3_+shadow_norm` → `S4_+binarized_clean` using batched OCR inference against `data/labels/plate_text_gt.csv`, reporting true **Exact Match (%)** and **Levenshtein Character Error Rate (CER %)**.
- [ ] **Tune Stage 2 localization parameters on the validation split:** Systematically tune morphological kernel sizes (`15×5` Black-Hat, `21×5` wide close, `15×5` + `7×11` compact close) and the 5-cue scoring weights (`0.35 / 0.25 / 0.20 / 0.15 / 0.05`) to close the Top-1 vs. Top-5 Recall gap.
- [ ] **Harden Stage 3 4-corner perspective warping:** Add stricter contour/border sanity checks in `try_perspective_warp()` so dirty or borderless plate crops cleanly fall back to Hough/Projection deskew instead of over-cropping on an inner character contour.
- [ ] **Wire a classical digit classifier onto Stage 5 segmentation (optional DIP credit):** Train a lightweight classical **HOG + Linear SVM** or **Template Matching** recognizer directly on Stage 5's segmented Line 2 digits (`০–৯` / `0–9`) so Stage 5 directly drives recognition.
- [ ] **Evaluate optional DIP extensions (if needed for final report):**
  - [ ] **Frequency-domain deblurring (2D FFT + Wiener Filter)** for motion-blurred moving-vehicle plates.
  - [ ] **HSV color-space plate cues** to detect green commercial BRTA plates and yellow English plates alongside Black-Hat morphology.

---

## Phase 4: Deep Learning Upgrades (YOLO Localization + Custom Bilingual OCR)

- [ ] **Train a fine-tuned YOLOv8n / YOLOv11n (or YOLO-OBB) plate localizer:**
  - [ ] Train a 2-class detector (`0: bn_plate`, `1: en_plate`) on merged Bangla + English + synthetic + negative background (`bn_no_plate_samples`) images.
  - [ ] Benchmark **YOLO vs. Stage 2 Classical DIP** head-to-head on the exact same test split (`Top-1 IoU ≥ 0.5`, `Mean IoU`, failure-case comparison, and `ms/img` latency).
- [ ] **Replace general-purpose Surya OCR with fast, domain-specific bilingual plate OCR:**
  - [ ] **Option A — 2nd-Stage YOLO Character/Region Detector:** Train on the KUET Character Recognition subset (`data/datasets/bengali_ocr_crops/`, 27+ classes) plus synthetic plates to detect digits, class letters, and metro/district tokens directly at real-time speed.
  - [ ] **Option B — Custom CRNN + CTC Recognizer:** Train a compact CNN + BiLSTM + CTC sequence recognizer directly on real + synthetic Bangla and English plate crops.
- [ ] **Add a BRTA Rule-Based Post-Correction Layer:**
  - [ ] Fuzzy-match Line 1 metro/district names and vehicle class letters against the finite official BRTA vocabulary (e.g., `difflib.get_close_matches`).
  - [ ] Enforce `XX-XXXX` Bengali digit structure on Line 2 and valid alphanumeric regex rules on English plates.

---

## Phase 5: Real-Time Live Camera & Automated Logging System (Final Project)

- [ ] **Live video stream ingestion:** Connect webcam, recorded traffic video, or RTSP/IP CCTV camera via `cv2.VideoCapture`.
- [ ] **Multi-object vehicle/plate tracking:** Integrate **ByteTrack** (`model.track(persist=True)`) to assign a persistent `track_id` to each vehicle across consecutive frames.
- [ ] **Sharpness-based frame gating:** Reuse Stage 1's Laplacian Variance metric (`compute_sharpness()`) to skip motion-blurred frames and select only the sharpest plate crops per `track_id`.
- [ ] **Asynchronous OCR worker queue:** Offload Stages 3–6 (rectification + OCR) to a background thread/queue so live detection + display runs smoothly at **15–30 FPS**.
- [ ] **Multi-frame temporal majority voting:** Aggregate OCR predictions across the 5–10 sharpest frames of each `track_id` to output one high-confidence confirmed plate string.
- [ ] **Deduplicated automated logging:** Enable `PlateLogger(cooldown_seconds=60)` (Excel-safe UTF-8-SIG `logs/plate_log.csv`, plus optional SQLite or web dashboard export) so each passing vehicle is recorded once with timestamp, confidence, and saved plate crop.
- [ ] **Real-time Unicode HUD overlay:** Render bounding boxes, `track_id`, live FPS, and confirmed plate text using a Bangla-capable Pillow (`ImageDraw` + TrueType Bangla font) overlay (since OpenCV's `cv2.putText` cannot render Bengali Unicode).
