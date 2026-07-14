# PCOS Detection with Machine Learning and Neural Networks

A multimodal study comparing classical machine learning and neural networks for detecting Polycystic Ovary Syndrome (PCOS) from two data types: structured clinical records and ovarian ultrasound images.

Graduate course project — IS675, Deep Learning for Business, California State University Long Beach (December 2025).
Team: Bruna Costa (Lacerda), Garrett Book, Mark Le.

**This is a proof of concept, not a clinical tool.** It is trained on public academic datasets, not clinical data, and is not suitable for diagnosis. See "Limitations" below.

## Problem

PCOS is a common endocrine disorder and a leading cause of anovulatory infertility, with long-term cardiometabolic risks. Early identification matters for preventive care. This project asks a narrow question: how well do different modeling approaches separate PCOS from non-PCOS cases, and which approach is the better backbone for a future multimodal decision-support tool?

## Data

- **Clinical tabular** — ~541 anonymized patient records, ~43 features after cleaning (anthropometric, menstrual history, hormonal assays, ultrasound findings). 177 PCOS / 364 non-PCOS (~33% positive). Public Kaggle dataset.
- **Ultrasound images** — 11,784 grayscale images, two classes (6,784 infected / 5,000 healthy), multi-resolution. Public Kaggle dataset.

## Approach

Structured with CRISP-DM.

**Tabular pipeline** — merged two source datasets on patient ID, median imputation for numeric gaps, object-to-numeric coercion, correlation review (strong multicollinearity across body-composition features), stratified train/test split, StandardScaler fit on train only to avoid leakage. Class imbalance handled with `class_weight='balanced'` (LR, RF), sample weights (GB, XGBoost), and class-weighted cross-entropy (MLP).

Models: Logistic Regression, Random Forest, Gradient Boosting, XGBoost, and a PyTorch MLP (two hidden layers, batch norm, ReLU, dropout 0.3). Three rounds of hyperparameter tuning prioritizing ROC-AUC and PCOS recall over raw accuracy.

**Image pipeline** — torchvision transforms, resize to 225×225, channel-wise z-score normalization computed on the training subset.

Models: a custom CNN (three conv blocks 16→32→64, adaptive average pooling, MLP head) versus a classical baseline of HOG descriptors (8 orientations, 16×16 cells, 2×2 blocks) → PCA (95% variance) → SVM. Running both enables a direct comparison of learned versus hand-crafted features, and gives a sanity check against overfitting.

## Results

Held-out stratified test set of 2,358 images.

| Model | Data | Test accuracy | Notes |
|---|---|---|---|
| Baseline CNN | Ultrasound | 0.96 | ROC-AUC 0.994; 50 FN / 41 FP |
| Regularized CNN (dropout 0.3) | Ultrasound | 0.94 | ROC-AUC 0.984 |
| HOG + PCA + SVM | Ultrasound | 0.996 | Near-perfect class separation |
| Logistic Regression (tuned) | Clinical | — | Best PCOS recall (0.917) |
| Gradient Boosting (tuned) | Clinical | — | Best PCOS F1 (0.886) |
| MLP | Clinical | ~0.88 | ROC-AUC 0.952, PCOS recall 0.889 |

Two findings worth naming:

1. **A well-tuned classical pipeline beat the deep network on this dataset.** HOG + SVM outperformed the custom CNN, suggesting hand-crafted gradient features align closely with the underlying structure of these images.
2. **More regularization was not better.** The baseline CNN without dropout beat the regularized version by 2 points, with train and validation accuracy closely aligned — no meaningful overfitting to correct for. Optimal regularization is data- and architecture-dependent, and worth validating rather than assuming.

Model selection depends on the cost of error: recall matters most in a screening context (missed cases delay care), while F1 is the better guide when false positives carry real cost in follow-up testing and patient anxiety.

## Limitations

- Binary classification on a single integrated dataset, with no external multi-center validation.
- Clinical and image data are prepared and aligned but **not** fused into a joint multimodal model; reported image results are image-only.
- The data is academic, not clinical. Real ultrasounds contain conditions beyond PCOS that can present similarly.
- Three competing diagnostic frameworks exist (NIH 1990, Rotterdam 2003, AE-PCOS 2006) with sometimes conflicting criteria, which complicates building a consistent labeled dataset.
- Clinical features such as BMI, weight, cycle regularity, and hirsutism scores overlap with protected characteristics; bias analysis would be required before any retraining for real use.

## Contents

- `Integrating_Neural_Networks_and_Machine_Learning_for_PCOS_Diagnosis.ipynb` — clinical tabular pipeline and models
- `final_version_ultrasound_pcos-deeplearning.ipynb` — ultrasound CNN and HOG+SVM pipeline
- `IS675_Final_Report.pdf` — full write-up, figures, and evaluation

## References

Suha, S. A., & Islam, M. N. (2022). An extended machine learning technique for polycystic ovary syndrome detection using ovary ultrasound image. *Scientific Reports*, 12, 17123.

Hosain, A., et al. (2022). PCONet: A convolutional neural network architecture to detect polycystic ovary syndrome (PCOS) from ovarian ultrasound images.

Datasets: PCOS Detection Using Ultrasound Images (Anagha Choudhari, Kaggle); PCOS and infertility clinical dataset (Prasoon Kottarathil, Kaggle).
