# CBIS-DDSM Breast Cancer AI Project — Poster Flowcharts

This file contains compact, scientifically verified **Mermaid flowcharts** and **Canva copy-paste blocks** for the **1 m × 1 m Avishkar Research Competition Poster**.

---

## 1. General-Audience Poster Flowchart (Plain Language, Non-Technical Friendly)

Designed for judges, doctors, professors, and visitors from all academic backgrounds to grasp the complete workflow in 15 seconds:

```mermaid
flowchart TD
    A["1. Collect & Check X-Rays: 3,568 Breast Mammograms (1,566 Patients)"]
    B["2. Clean Images: Standardize brightness & verify full breast scans"]
    C["3. Filter Testing: Tested contrast & 8 noise filters; kept clean scans so tiny cancer spots are not blurred"]
    D["4. Fair Patient Split (No Cheating): Learn (2,239) | Tune (542) | Unseen Exam (644)"]
    Q["Removed 31 Overlapping Patients (143 Scans) to prevent AI memorization"]
    E["5. Laptop-Ready AI Setup: Runs on 4 GB GPU; trained to penalize missed cancers 1.45x more"]
    F["6. Compare 4 AI Models: Simple Baseline AI vs ResNet-50, DenseNet-121 & EfficientNet-B0"]
    G["7. Unseen Exam Results (644 Scans): ResNet-50 best overall (67.4% Acc) | DenseNet-121 catches most cancers (81.7%)"]
    H["8. Adjustable Risk Cutoff (542 Tune Scans): Prioritize catching >=85% cancers OR avoiding false biopsies (86.9% safe clear)"]

    A --> B --> C --> D
    D -.->|"Leakage Fix"| Q
    D --> E --> F --> G --> H
```

---

## 2. Technical Pipeline Flowchart (For AI / Engineering Judges)

Includes exact pipeline stages, preprocessing metrics, model parameters, and statistical verification:

```mermaid
flowchart TD
    S0["Stages 1-4: CBIS-DDSM Audit & QC (3,568 Records | 1,566 Patients | 3,032 Canonical Views)"]
    S5["Stage 5: Baseline Preprocessing (Grayscale | Conservative Crop | 1-99% Norm | Native Res)"]
    S6["Stages 6-11: Pilot Study (N=16) - CLAHE (4.93 bits) & 8 Denoisers (Median 36.06 dB PSNR)"]
    S12["Stage 12: C1 Baseline Selected for Training (C2-C5 Shortlisted for Ablation)"]
    S13["Stage 13: Zero-Leakage Split - Train 2,239 (973 pts) | Val 542 (244 pts) | Test 644 (318 pts)"]
    Q["Quarantined: 31 Cross-Split Patients (143 Records: 83 Train + 60 Test)"]
    S14["Stages 14-16: 256x256 1-Ch Weight Avg + AMP FP16 (4 GB RTX 2050) + pos_weight=1.447"]
    M["4 Models: Baseline CNN (0.42M) | ResNet-50 (23.50M) | DenseNet-121 (6.95M) | EfficientNet-B0 (4.01M)"]
    S17["Stages 17-18: Frozen Test (N=644, tau=0.50) + McNemar Test (k=6, alpha=0.05)"]
    S19["Stage 19 Phases A-B: Val Threshold Sweep (N=542, tau=0.20..0.80) - >=85% Sens or 86.86% Spec"]

    S0 --> S5 --> S6 --> S12 --> S13
    S13 -.->|"Excluded"| Q
    S13 --> S14 --> M --> S17 --> S19
```

---

## 3. Canva Copy-Paste Box Text (For Centre Column of 1 m × 1 m Poster)

Use these 8 short boxes top-to-bottom with downward arrows:

1. **Box 1 `[Navy #0F2C59]` — 1. Collect & Check X-Rays:**  
   `3,568 full breast mammograms from 1,566 patients verified for quality.`
2. **Box 2 `[Teal #008080]` — 2. Standardize Scans:**  
   `Converted to clean grayscale and balanced image brightness across all scans.`
3. **Box 3 `[Teal #008080]` — 3. Enhancement & Filter Testing:**  
   `Tested contrast & 8 noise-removal filters; kept clean scans so tiny cancer spots stay sharp.`
4. **Box 4 `[Teal #008080]` — 4. Fair Patient Split (Zero Cheating):**  
   `Separated patients strictly: Learn (2,239) | Tune (542) | Final Exam (644).`
   - **Side Callout `[Red #C0392B]` — Data Leak Fixed:** `Removed 31 overlapping patients (143 scans) found in both official train & test sets.`
5. **Box 5 `[Navy #0F2C59]` — 5. Laptop-Friendly AI Training:**  
   `Adapted AI for grayscale on a 4 GB laptop GPU; penalized missed cancers 1.45× more than false alarms.`
6. **Box 6 `[Teal #008080]` — 6. Compare 4 AI Models:**  
   `Tested 1 Simple AI vs. 3 Advanced AIs (ResNet-50, DenseNet-121, EfficientNet-B0) to classify Benign vs. Malignant.`
7. **Box 7 `[Navy #0F2C59]` — 7. Final Exam on 644 Unseen Scans:**  
   `Advanced AIs significantly beat the simple AI: ResNet-50 led accuracy (67.4%); DenseNet-121 caught 81.7% of cancers.`
8. **Box 8 `[Teal #008080]` — 8. Flexible Clinical Cutoff (542 Tune Scans):**  
   `Doctors can tune alert threshold to catch >=85% of cancers (screening) or reduce false biopsies (86.9% specificity).`
