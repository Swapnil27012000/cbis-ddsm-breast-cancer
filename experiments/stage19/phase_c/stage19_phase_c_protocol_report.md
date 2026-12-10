# Stage 19.2 — Revised Phase C Protocol & Discrepancy Investigation Report

**Document Version:** 1.0.0  
**Date:** 2026-10-23  
**Status:** **PRE-EXECUTION PROTOCOL (FROZEN FOR REVIEW — TRAINING NOT STARTED)**  
**Scope:** ResNet-50 Discrepancy Audit, Primary Selection Criterion Formalization, Six-Run Standardization, and Controlled Pilot Plan.

---

## 1. Section A: ResNet-50 Validation Discrepancy Investigation

### 1.1 The Mathematical Facts
Between the original Stage 15 training validation log and Stage 19 Phase A frozen validation baseline, the confusion matrices on the exact same 542 validation cases (**312 Benign, 230 Malignant**) were:

$$\text{Stage 15 (AMP Inference)}: \begin{bmatrix} TN=241 & FP=71 \\ FN=63 & TP=167 \end{bmatrix} \implies \text{Acc} = \frac{408}{542} = \mathbf{75.28\%}, \ \text{Sens} = \mathbf{72.61\%}, \ \text{Spec} = \mathbf{77.24\%}$$

$$\text{Stage 19 Phase A (FP32 Inference)}: \begin{bmatrix} TN=242 & FP=70 \\ FN=62 & TP=168 \end{bmatrix} \implies \text{Acc} = \frac{410}{542} = \mathbf{75.65\%}, \ \text{Sens} = \mathbf{73.04\%}, \ \text{Spec} = \mathbf{77.56\%}$$

- Net shift: Exactly **1 Benign case** changed from $FP \to TN$, and **1 Malignant case** changed from $FN \to TP$.
- Total correct classifications increased by $+2$ cases ($408 \to 410$, $+0.37\%$ accuracy).
- ROC-AUC remained practically identical ($0.83257 \to 0.83264$, $\Delta = +0.00007$).

### 1.2 Limitation: Historical Per-Record Serialization
As documented in [`data/metadata/stage15/stage15_2_metric_consistency_audit.md`](file:///C:/Users/swapn/Project/Breast_Cancer/cbis-ddsm-breast-cancer/data/metadata/stage15/stage15_2_metric_consistency_audit.md#L24), Stage 15 serialized epoch-level aggregate metrics, configuration JSONs, and the final confusion matrix, but **did not serialize the 542 raw sample-level floating point logits to CSV**. 

Consequently, we cannot perform an offline string match between two pre-existing CSVs to reveal the exact patient IDs without re-evaluating Stage 15's exact inference code.

### 1.3 Mathematical Impossibility of Previous Examples
In earlier discussions, candidate cases with predicted probabilities of $p = 0.5099$ and $p = 0.4718$ were cited as potential boundary cases. **That explanation was mathematically flawed and is formally corrected here**:
- $p = 0.5099$ corresponds to logit $z = +0.0398$.
- $p = 0.4718$ corresponds to logit $z = -0.1125$.
- A typical numerical precision variance between FP16 and FP32 in deep networks is on the order of $\Delta z \approx \pm 0.005$ ($\Delta p \approx \pm 0.001$).
- A $\pm 0.001$ probability drift could never push a case at $p = 0.4718$ across the strict threshold $\tau = 0.50000$ (it would only reach $\approx 0.473$).
- **The true flipped cases must possess logits in the micro-boundary interval $|z| \le 0.010$ ($p \in [0.4975, 0.5025]$)**, OR the difference was influenced by non-deterministic cuDNN convolution algorithms under batch size 8 vs. batch size 32.

### 1.4 Controlled Verification Script
To identify the exact two record IDs empirically under identical runtime conditions, a standalone diagnostic script has been created:
[`scripts/reproduce_resnet_discrepancy.py`](file:///C:/Users/swapn/Project/Breast_Cancer/cbis-ddsm-breast-cancer/scripts/reproduce_resnet_discrepancy.py)

This script loads `models/stage15_resnet50/resnet50_best.pt`, passes all 542 validation images in Mode 1 (AMP FP16, batch size 8) and Mode 2 (Full FP32, batch size 32), compares logits and binary decisions record by record, and outputs [`experiments/stage19/results/resnet_amp_vs_fp32_discrepancy_audit.csv`](file:///C:/Users/swapn/Project/Breast_Cancer/cbis-ddsm-breast-cancer/experiments/stage19/results/resnet_amp_vs_fp32_discrepancy_audit.csv).

---

## 2. Section B: Definition of the Primary Selection Objective

Before initiating Phase C, the primary model-selection criterion is formally locked:

> ### Primary Objective:
> **Minimum Weighted Validation Binary Cross-Entropy Loss (`val_loss`)**  
> $$\mathcal{L}_{\text{BCE}} = -\frac{1}{N} \sum_{i=1}^N \left[ w \cdot y_i \log(\hat{p}_i) + (1 - y_i) \log(1 - \hat{p}_i) \right], \quad w = 1.446995$$

### Methodological Invariants:
1. **Clinical Risk Asymmetry**: The weighting factor $w = \frac{1,324}{915} \approx 1.447$ is derived directly from the training split class ratio. It penalizes missed malignant lesions (false negatives) $1.45\times$ more severely than false alarms (false positives).
2. **Not Described as Calibration**: Weighted BCE is **not** a probability calibration metric; it is an empirically weighted risk minimization objective that guides gradient descent and early stopping towards the clinically sensitive regime.
3. **Secondary Outcomes Reported**: Validation Accuracy, Sensitivity, Specificity, Precision, F1-Score, and ROC-AUC will be reported for every epoch and checkpoint as required guardrail metrics.
4. **Tie-Breaker Rule**: If two competing configurations achieve validation loss within $\Delta \le 0.005$, the model with the higher **Validation ROC-AUC** will be selected.
5. **No Post-Hoc Objective Switching**: This primary objective is fixed prior to training and will not be altered after observing Phase C results.

---

## 3. Section C: Standardized Protocol Across All Six Runs

Every run in the initial Phase C wave adheres to identical architectural and training controls:

### 3.1 Architecture Initialization Protocol
- **DenseNet-121**:
  - Backbone: `DenseNet121_Weights.IMAGENET1K_V1`.
  - Input Layer Adaptation: `features.conv0` ($7 \times 7$, stride 2, pad 3) adapted to `in_channels=1` via channel weight averaging:
    $$W_{\text{gray}} = \frac{1}{3} \sum_{c=1}^3 W_{\text{rgb}}^{(c)} = W_{\text{rgb}}.\text{mean}(\text{dim}=1, \text{keepdim}=\text{True})$$
  - Classifier Head: `nn.Sequential(nn.Dropout(0.3), nn.Linear(1024, 1))`. The linear layer weights are initialized using Kaiming uniform ($a = 1.0$) with zero bias.
- **ResNet-50**:
  - Backbone: `ResNet50_Weights.DEFAULT`.
  - Input Layer Adaptation: `conv1` ($7 \times 7$, stride 2, pad 3) adapted to `in_channels=1` via channel weight averaging:
    $$W_{\text{gray}} = W_{\text{rgb}}.\text{mean}(\text{dim}=1, \text{keepdim}=\text{True})$$
  - Classifier Head: `nn.Sequential(nn.Dropout(0.3), nn.Linear(2048, 1))`. The linear layer weights are initialized using Kaiming uniform ($a = 1.0$) with zero bias.

### 3.2 Dataset and Manifest Integrity
- **Training Set**: Exactly 2,239 records across 973 patients from [`data/metadata/stage13/classification_train_manifest.csv`](file:///C:/Users/swapn/Project/Breast_Cancer/cbis-ddsm-breast-cancer/data/metadata/stage13/classification_train_manifest.csv). Used exclusively for gradient updates.
- **Validation Set**: Exactly 542 records across 244 patients from [`data/metadata/stage13/classification_val_manifest.csv`](file:///C:/Users/swapn/Project/Breast_Cancer/cbis-ddsm-breast-cancer/data/metadata/stage13/classification_val_manifest.csv). Used exclusively for early stopping and checkpoint selection.
- **Test Set Isolation**: The clean test set (644 records) is **strictly held back, blinded, and unmounted**.

### 3.3 Gradient Accumulation & Loss Scaling
- Micro-batch size: `8` | Gradient accumulation steps: `2` | Effective batch size: `16`.
- **Scaling Formula**: Each micro-batch loss is scaled by $\frac{1}{\text{accum\_steps}}$ prior to backward pass:
  ```python
  loss = criterion(logits, targets) / accum_steps
  scaler.scale(loss).backward()
  ```
- **Trailing Window Flush**: If the total number of training batches is odd ($280 \text{ batches} / 2 = 140 \text{ clean windows}$), any trailing batch triggers `scaler.step(optimizer)`, `scaler.update()`, and `optimizer.zero_grad()`.

### 3.4 Dual Precision Standards
- **Training**: Executed with Automatic Mixed Precision (`torch.amp.autocast('cuda')` + `GradScaler`) to operate within the 4 GB VRAM limit.
- **Validation**: Every validation epoch and checkpoint evaluation is executed in **strict full-precision FP32** (`torch.no_grad()`, no autocast) to prevent precision-induced threshold shifts.

### 3.5 Checkpoint & Artifact Isolation
- Checkpoints are saved exclusively to: `experiments/stage19/phase_c/checkpoints/<run_id>_best_loss.pt`.
- Per-epoch training/validation progression is logged to: `experiments/stage19/phase_c/logs/<run_id>_history.csv`.
- No files in `models/`, `data/metadata/stage13/`, or `results/` are modified.

---

## 4. Section D: Controlled Execution Matrix & Pilot Sequence

### 4.1 The Six-Run Search Matrix

| Run ID | Architecture | Initial LR ($\eta$) | Weight Decay ($\lambda$) | Effective Batch Size | Max Epochs (Patience) | Target Hypothesis |
|---|---|:---:|:---:|:---:|:---:|---|
| **`C1_DN_lr3e5_wd1e4`** *(PILOT)* | DenseNet-121 | $3 \times 10^{-5}$ | $1 \times 10^{-4}$ | 16 ($8 \times 2$) | 15 (5) | Slower, conservative adaptation of DenseNet-121 |
| **`C2_DN_lr1e4_wd1e3`** | DenseNet-121 | $1 \times 10^{-4}$ | $1 \times 10^{-3}$ | 16 ($8 \times 2$) | 15 (5) | $10\times$ stronger regularization against training memorization |
| **`C3_DN_lr3e4_wd1e4`** | DenseNet-121 | $3 \times 10^{-4}$ | $1 \times 10^{-4}$ | 16 ($8 \times 2$) | 15 (5) | Accelerated adaptation benchmark |
| **`C4_RN_lr3e5_wd1e4`** | ResNet-50 | $3 \times 10^{-5}$ | $1 \times 10^{-4}$ | 16 ($8 \times 2$) | 15 (5) | Prevent ResNet loss degradation after Epoch 4 |
| **`C5_RN_lr1e4_wd1e3`** | ResNet-50 | $1 \times 10^{-4}$ | $1 \times 10^{-3}$ | 16 ($8 \times 2$) | 15 (5) | Stronger $L_2$ regularization on 23.5M parameters |
| **`C6_RN_lr3e5_wd1e3`** | ResNet-50 | $3 \times 10^{-5}$ | $1 \times 10^{-3}$ | 16 ($8 \times 2$) | 15 (5) | Combined conservative LR and strong weight decay |

### 4.2 Pilot Execution Protocol
Before running the full 6-run wave, **Run C1 (`C1_DN_lr3e5_wd1e4`)** will be executed as an isolated pilot.
- **Verification Gates**:
  1. Confirm peak GPU memory consumption does not exceed 3,500 MB VRAM (safety margin on 4,096 MB).
  2. Confirm `experiments/stage19/phase_c/checkpoints/C1_DN_lr3e5_wd1e4_best_loss.pt` is generated and loadable via `torch.load(..., weights_only=False)`.
  3. Confirm `experiments/stage19/phase_c/logs/C1_DN_lr3e5_wd1e4_history.csv` records all 11 standardized columns.
- **Gate Decision**: If C1 succeeds, Runs C2–C6 will proceed sequentially. If C1 encounters OOM or artifact errors, execution halts immediately for debugging.

### 4.3 Multi-Seed Repeat Policy
A single run per configuration does not establish general statistical superiority. After all 6 runs conclude:
- The top-performing configuration for DenseNet-121 and ResNet-50 will be identified based on `val_loss`.
- A recommendation will be presented to validate these candidates across 2 additional random seeds (e.g., seeds `1337` and `2024`) before declaring a definitive hyperparameter recommendation.

---

## 5. Execution Command for Pilot Run

Once Docker Desktop is active, the single pilot run can be launched with:

```powershell
docker compose run --rm cbis-ddsm-ai python experiments/stage19/phase_c/run_phase_c.py --pilot-only
```

---

## 6. Current Status

The Phase C configuration [`experiments/stage19/phase_c/configs/phase_c_config.yaml`](file:///C:/Users/swapn/Project/Breast_Cancer/cbis-ddsm-breast-cancer/experiments/stage19/phase_c/configs/phase_c_config.yaml) and runner [`experiments/stage19/phase_c/run_phase_c.py`](file:///C:/Users/swapn/Project/Breast_Cancer/cbis-ddsm-breast-cancer/experiments/stage19/phase_c/run_phase_c.py) are prepared. 

**Per instructions, no training has been initiated.** Awaiting user review and authorization to proceed with the pilot run.
