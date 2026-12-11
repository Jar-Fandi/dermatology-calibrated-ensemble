# Leakage-Free Dermatology Differential Diagnosis, Overfitting Audit & Confidence-Gated Selective Prediction

This repository contains the reproducible code, `5×5` nested cross-validation benchmark, explicit overfitting audit, and diagnostic figures for **Erythemato-Squamous Disease (ESD) Differential Diagnosis** on the UCI / Kaggle *Dermatology Data Set* (`366` patients, `34` predictors: `12` clinical + `22` histopathological, `6` classes).

## Key Contributions
1. **Leakage-Free Per-Family Pipelines:** Strict in-fold `StandardScaler -> SimpleImputer(median)` for scale-sensitive models (`LogisticRegression`, `SVC`) and `SimpleImputer(median)` for tree ensembles (`RandomForest`, `XGBoost`), retaining all `366` records (including `8` missing `age` values) and proving empirically why unscaled `SVC` collapses (`0.5818` vs `0.9709` Macro F1).
2. **`CalibratedDiverseEnsemble` + Confidence-Gated Triage:** A zero-meta-parameter soft-voting ensemble combining `LogisticRegression`, `SVC(probability=True)`, `CalibratedClassifierCV(RandomForest)`, and `CalibratedClassifierCV(XGBoost)`. Achieves the highest Macro ROC-AUC (`0.9994 ± 0.0007`), cuts the Log-Loss generalization gap (`+0.0412` vs `+0.0753` for RF and `+0.0681` for XGB), and enables Confidence-Gated Risk–Coverage Triage (`100.00%` selective accuracy at `86.0%` coverage, $\tau = 0.80$, eliminating all `41` borderline *Seborrheic dermatitis* vs. *Pityriasis rosea* errors).
3. **Honest `5×5` Repeated Stratified Nested CV (`25` Outer Folds, `1,830` OOF Predictions):**
   - `RandomForest`: Best single discriminative classifier (Macro F1 `0.9759 ± 0.0160`, Accuracy `0.9787 ± 0.0143`, MCC `0.9737 ± 0.0176`).
   - `XGBoost`: Best-calibrated individual model (Log-Loss `0.1169 ± 0.0380`, Brier `0.0468 ± 0.0218`).
   - `CalibratedDiverseEnsemble`: Best Macro ROC-AUC (`0.9994 ± 0.0007`), Macro F1 (`0.9721 ± 0.0202`), Brier (`0.0477 ± 0.0191`).
4. **Explicit Overfitting Audit (Section 5B):** All 5 models pass $|\Delta_{\text{F1}}| < 0.05$ across 25 outer folds and exhibit stable, converging 5-fold stratified learning curves:

| Model | Train Macro F1 | OOF Macro F1 | $\Delta$ F1 (Train - OOF) | $\Delta$ Acc | $\Delta$ LogLoss (OOF - Train) | Check (<0.05) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LogisticRegression | 0.9867 ± 0.0093 | 0.9703 ± 0.0192 | +0.0164 ± 0.0196 | +0.0149 | +0.0314 | PASS |
| SVC | 0.9859 ± 0.0058 | 0.9712 ± 0.0165 | +0.0148 ± 0.0188 | +0.0137 | +0.0577 | PASS |
| RandomForest | 0.9989 ± 0.0020 | 0.9759 ± 0.0157 | +0.0230 ± 0.0163 | +0.0204 | +0.0753 | PASS |
| XGBoost | 0.9980 ± 0.0025 | 0.9699 ± 0.0196 | +0.0281 ± 0.0205 | +0.0250 | +0.0681 | PASS |
| CalibratedDiverseEnsemble | 0.9991 ± 0.0016 | 0.9721 ± 0.0198 | +0.0270 ± 0.0199 | +0.0238 | +0.0412 | PASS |

## Scientific Paper (IEEE Conference Template — Overleaf)
- **Read-Only Overleaf Link:** [View IEEE Paper on Overleaf](https://www.overleaf.com/project/6b1bcb74df1b46f4275b2e45/share#2a3db4b3a21f361a3edb0f3806f9690ad7278cf4584d4fb6)

## Repository Structure
- `Machine_Learning_EAS.ipynb` — Canonical end-to-end executed Colab/Jupyter notebook (all 6 deployment smoke tests passing).
- `figures/` (or root `fig_*.png`) — High-resolution diagnostic, benchmark, overfitting audit, ablation, triage, and permutation importance plots.
- `metrics_summary.json` — Canonical numeric summary used across the IEEE conference paper and presentation slides.
- `requirements.txt` — Python dependencies.

## Dataset & Primary Reference
- UCI Machine Learning Repository / Kaggle: [Dermatology Dataset Classification](https://www.kaggle.com/datasets/olcaybolat1/dermatology-dataset-classification)
- H. A. Güvenir, G. Demiröz, and N. İlter, "Learning differential diagnosis of erythemato-squamous diseases using voting feature intervals," *Artificial Intelligence in Medicine*, vol. 13, no. 1–2, pp. 147–165, 1998.
