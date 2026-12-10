# Stage 19 — Controlled Accuracy Improvement Experiments

## 1. Executive Summary & Reference Benchmarks

Stage 19 establishes a rigorous, controlled, and patient-isolated experimental protocol for exploring potential performance improvements across the pretrained deep learning models developed in Stages 14–16.

### Current Reference Results (Stage 17 Frozen Test Benchmark)
- **ResNet-50 Test Accuracy:** **67.39%** (Sensitivity: 63.04%, Specificity: 70.28%, ROC-AUC: 0.7380)
- **DenseNet-121 Test Accuracy:** **63.35%** (Sensitivity: **81.71%**, Specificity: 51.16%, ROC-AUC: **0.7479**)
- **EfficientNet-B0 Test Accuracy:** **65.06%** (Sensitivity: 75.10%, Specificity: 58.40%, ROC-AUC: 0.7383)

> [!IMPORTANT]
> **Scientific Disclosure:**  
> These metrics serve strictly as frozen reference baselines. They are **not** guaranteed improvement targets. In screening mammography on uncropped full-field images downscaled to $256 \times 256$, improvements must be empirically earned and validated, not assumed. No target accuracy is promised.

---

## 2. Strict Methodological Rules (Rules 1–8)

1. **Preservation of Past Artifacts:** All existing checkpoints (`models/stage14_baseline_cnn`, `models/stage15_resnet50`, `models/stage16_densenet121`, `models/stage16_efficientnet_b0`), Stage 13 manifests, Stage 17 prediction CSVs, and Stage 18 research synthesis reports remain strictly read-only and immutable.
2. **Zero Training on Validation or Test Sets:** Fitting and backpropagation are strictly confined to the 2,239 training records. Validation data ($N=542$) is used solely for model selection and checkpoint monitoring. Test data ($N=644$) is strictly held back and blinded.
3. **Validation-Guided Selection:** Hyperparameters, decision thresholds, and preprocessing strategies will be selected exclusively based on validation metrics.
4. **No Test Contamination:** Test metrics will never be inspected or used to guide iterative engineering decisions.
5. **Dedicated Workspace:** All Stage 19 configurations, logs, checkpoints, and evaluation results reside in `experiments/stage19/`.
6. **Data & Patient Integrity:** Full patient-level isolation between splits is re-verified before any execution. The 31 cross-partition conflict patients (143 records) remain quarantined. Binary labels remain fixed: $0 = \text{Benign}$, $1 = \text{Malignant}$.
7. **Consistent Upstream Preprocessing:** Image dimensions, intensity rescaling, channel normalization, and luminance-preserving channel adaptations are rigorously audited before modifying input resolution.
8. **Hardware & VRAM Budget (4 GB Limit):** All architectures and batch configurations are designed to operate safely within 4,096 MB VRAM (NVIDIA RTX 2050), leveraging Automatic Mixed Precision (AMP), gradient accumulation, and scheduled cache clearance.

---

## 3. Dataset Architecture & Split Verification

All experiments strictly utilize the verified Stage 13 patient-level split manifests:

| Manifest File | Role | Patients | Total Records | Benign ($y=0$) | Malignant ($y=1$) | Class Imbalance Ratio |
|---|---|:---:|:---:|:---:|:---:|:---:|
| [`classification_train_manifest.csv`](file:///c:/Users/swapn/Project/Breast_Cancer/cbis-ddsm-breast-cancer/data/metadata/stage13/classification_train_manifest.csv) | Parameter Optimization | 973 | 2,239 | 1,324 | 915 | 1.45 : 1.00 |
| [`classification_val_manifest.csv`](file:///c:/Users/swapn/Project/Breast_Cancer/cbis-ddsm-breast-cancer/data/metadata/stage13/classification_val_manifest.csv) | Validation Selection | 244 | 542 | 312 | 230 | 1.36 : 1.00 |
| [`classification_test_manifest.csv`](file:///c:/Users/swapn/Project/Breast_Cancer/cbis-ddsm-breast-cancer/data/metadata/stage13/classification_test_manifest.csv) | Final Benchmark (Blinded) | 318 | 644 | 387 | 257 | 1.51 : 1.00 |
| [`quarantined_conflict_manifest.csv`](file:///c:/Users/swapn/Project/Breast_Cancer/cbis-ddsm-breast-cancer/data/metadata/stage13/quarantined_conflict_manifest.csv) | Contamination Quarantine | 31 | 143 | 88 | 55 | 1.60 : 1.00 |

**Patient-Level Isolation Constraint:**
$$\text{Train Patients} \cap \text{Val Patients} = \emptyset, \quad \text{Train Patients} \cap \text{Test Patients} = \emptyset, \quad \text{Val Patients} \cap \text{Test Patients} = \emptyset$$

---

## 4. Experiment Sequence Design (Phases A through F)

### Phase A: Validation-Only Baseline Reproduction
- **Objective:** Evaluate all existing candidate checkpoints directly on the 542-sample validation set at the standard $\tau = 0.50$ threshold.
- **Compute:** Zero retraining; pure inference (~15–20 seconds per model).
- **Deliverable:** Baseline validation metrics ($TN, FP, FN, TP$, Accuracy, Sensitivity, Specificity, Precision, F1-Score, ROC-AUC, Weighted/Unweighted Log-loss).

### Phase B: Post-Hoc Validation Decision Threshold Optimization ($\tau$-Sweep)
- **Objective:** Re-evaluate validation predictions across decision thresholds $\tau \in [0.20, 0.80]$ in steps of $0.02$ without retraining.
- **Hypothesis:** Because models were trained with positive class weighting ($pos\_weight = 1.447$), the default cutoff $\tau = 0.50$ produces high sensitivity but penalizes specificity and accuracy. Adjusting $\tau$ on the validation set may optimize:
  1. **$F_1$-Optimal Threshold ($\tau_{F1}^*$):** Maximizes harmonic mean of precision and recall.
  2. **Youden's Index Threshold ($\tau_J^*$):** Maximizes $J = \text{Sensitivity} + \text{Specificity} - 1$.
  3. **High-Sensitivity Screening Threshold:** Attains $\ge 85\%$ sensitivity while maximizing specificity.
- **Compute:** Zero retraining; vectorized numpy evaluation (< 5 seconds).

### Phase C: Small, Documented Learning-Rate and Weight-Decay Search
- **Objective:** Test a controlled hyperparameter grid on validation performance.
- **Grid:**
  - Architectures: DenseNet-121, EfficientNet-B0, ResNet-50
  - Learning Rate: $\eta \in \{3 \times 10^{-5}, 1 \times 10^{-4}, 3 \times 10^{-4}\}$
  - Weight Decay: $\lambda \in \{1 \times 10^{-5}, 1 \times 10^{-4}, 1 \times 10^{-3}\}$
  - Optimizer: AdamW, BCEWithLogitsLoss ($pos\_weight = 1.447$)
  - Epochs: 15 (Early stopping patience = 5 on validation loss)
  - Seeds: 42, 1337
- **Recording:** Training duration, best validation epoch, loss curve, all validation metrics, failed/negative runs.

### Phase D: Conservative, Clinically Appropriate Data Augmentation
- **Objective:** Alleviate overfitting by expanding visual diversity while strictly preserving anatomical mammographic plausibility.
- **Permitted Clinical Transforms:**
  - Bilateral horizontal flip ($p = 0.5$) — physiologically realistic (breasts are bilateral).
  - Subtle affine rotation ($\pm 7^\circ$) — represents minor patient positioning rotation.
  - Mild scale jitter ($0.95 - 1.05$) — represents variation in focal-spot compression distance.
  - Subtle brightness/contrast jitter ($\pm 5\%$) — simulates exposure gain differences.
- **Explicitly Forbidden:** Vertical flip ($p = 0.0$), large rotations ($> 15^\circ$), elastic warping (distorts spicular tumor margins and microcalcification geometry).

### Phase E: Resolution Scaling ($256 \times 256$ vs. Higher Resolution)
- **Objective:** Determine if higher input resolutions capture microcalcifications and architectural distortion more effectively without causing GPU Out-Of-Memory (OOM).
- **Comparison Matrix:**
  1. $256 \times 256$ (Baseline): Batch size 8, gradient accumulation 2 (Effective batch size = 16)
  2. $384 \times 384$: Batch size 6, gradient accumulation 3 (Effective batch size = 18)
  3. $512 \times 512$: Batch size 4, gradient accumulation 4 (Effective batch size = 16)
- **VRAM Control:** Automatic Mixed Precision (AMP), explicit gradient clearing, and CUDA cache emptying every 10 steps.

### Phase F: Controlled Preprocessing Alternatives
- **Objective:** Evaluate shortlisted Stage 12 preprocessing candidates against the baseline under identical architectural, seed, and hyperparameter controls.
- **Ablation Candidates:**
  - **C1 (Control):** Baseline 1–99% percentile normalization (clean control).
  - **C2 (CLAHE):** Contrast Limited Adaptive Histogram Equalization (clip limit 2.0, tile grid $8 \times 8$).
  - **C3 (Sharpening):** Unsharp Masking ($3 \times 3$ Gaussian kernel, strength 1.0).
  - **C5 (Denoising):** $3 \times 3$ Median filtering.

---

## 5. Compute Requirements and Feasibility Analysis (4 GB GPU)

| Resolution | Model | Params | Batch Size | Accum Steps | Peak VRAM (AMP) | Feasible on 4 GB? | Est. Time / Epoch |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| $256 \times 256$ | EfficientNet-B0 | 4.01M | 8 | 2 | ~1.2 GB | **YES (Safe)** | ~40 s |
| $256 \times 256$ | DenseNet-121 | 6.95M | 8 | 2 | ~1.8 GB | **YES (Safe)** | ~55 s |
| $256 \times 256$ | ResNet-50 | 23.51M | 8 | 2 | ~2.4 GB | **YES (Safe)** | ~70 s |
| $384 \times 384$ | EfficientNet-B0 | 4.01M | 6 | 3 | ~2.1 GB | **YES (Safe)** | ~75 s |
| $384 \times 384$ | DenseNet-121 | 6.95M | 6 | 3 | ~2.9 GB | **YES (Safe)** | ~105 s |
| $512 \times 512$ | EfficientNet-B0 | 4.01M | 4 | 4 | ~3.1 GB | **YES (Marginal)** | ~140 s |
| $512 \times 512$ | DenseNet-121 | 6.95M | 4 | 4 | ~3.8 GB | **YES (Near Limit)** | ~190 s |

---

## 6. Directory Structure & Implemented Code Changes

```
cbis-ddsm-breast-cancer/
├── experiments/
│   └── stage19/
│       ├── configs/
│       │   └── stage19_config.yaml         # Master YAML configuration
│       ├── checkpoints/                    # Isolated Stage 19 model weights
│       │   ├── phase_c/
│       │   ├── phase_d/
│       │   ├── phase_e/
│       │   └── phase_f/
│       ├── logs/                           # Per-run JSON logs
│       ├── results/                        # Master CSV & comparison summaries
│       │   └── stage19_master_experiments.csv
│       └── README.md                       # Comprehensive experiment documentation
└── src/
    └── experiments/
        └── stage19_experiment_engine.py    # Modular Python experiment engine
```

---

## 7. Reporting & Review Protocol

- **Every run** records: run ID, random seed, training duration, best validation epoch, validation loss, accuracy, sensitivity, specificity, precision, F1-score, ROC-AUC, and full confusion matrix.
- **Negative & failed runs** (including any CUDA OOM errors) are preserved in the master log with full diagnostic stack traces.
- **Review Confirmation:** No training or evaluation will begin until this read-only plan is reviewed and approved by the user.
