# Literature Review — Diabetes Diagnosis Risk Prediction (Binary Classification)

> Capstone Project · Sprint 1 · AIAP Foundation (Lumino course 25)
> Project: predict diabetes diagnosis risk at screening from 7 tabular features
> (`age`, `bmi`, `blood_pressure`, `fasting_glucose_level`, `cholesterol_level`,
> `physical_activity_frequency`, `family_history_of_diabetes` → `diabetes_diagnosis`).
> Dataset: synthetic, n = 1,000, positive class ≈ 15%.

## 1. Problem Framing

Diabetes screening triage is a **binary classification** problem with **moderate class
imbalance** (~15% positive). The two error types are not equally costly: a missed case
(false negative) means someone who needed follow-up doesn't get it, while a false
positive only costs an extra test. That asymmetry drives the choices below — model
selection and threshold tuning should favour **recall on the positive class**, with
precision kept at a workable level. Published screening evaluations agree: they report
sensitivity alongside specificity rather than accuracy alone (World Health
Organization, 2021).

## 2. Best Practices for Tabular Clinical Classification

### 2.1 Data splitting and validation

- **Stratified train/test split** (e.g. 80/20) preserving the positive-class ratio;
  with n = 1,000 and ~150 positives, the test set will contain ≈ 30 positives — small,
  so **stratified k-fold cross-validation** (k = 5 or 10) is recommended for all model
  comparison to reduce variance in metric estimates (Hastie, Tibshirani & Friedman, 2009).
- All scaling, imputation and feature selection must be **fitted inside each CV fold**
  (via `sklearn.pipeline.Pipeline`) to avoid leakage (Kaufman et al., 2012).

### 2.2 Preprocessing for the given features

- **No missing values** are expected (synthetic generation enforced constraints), but the
  pipeline still imputes defensively so a re-run against messier data would not break.
- Tree-based models (decision trees, random forests, gradient boosting) are **scale
  invariant**; linear models (logistic regression) and instance-based models (k-NN, SVM)
  require **standardisation** (`StandardScaler`).
- `family_history_of_diabetes` is binary (Present/Absent) → encode as 0/1; no one-hot
  expansion needed. `blood_pressure` arrives as a single numeric column (synthetic), so
  no systolic/diastolic parsing is required.
- **Outliers**: clinical ranges are already bounded by the dataset constraints
  (e.g. BMI 10–60, glucose 50–300 mg/dL); winsorisation is unnecessary. A range check is
  still good practice and doubles as a data-quality audit.

### 2.3 Handling the ~15% positive class

Literature consistently identifies three complementary levers (Chawla et al., 2002;
He & Garcia, 2009):

1. **Class weights** — `class_weight="balanced"` for loss-based models; cost-free and
   usually the first thing to try.
2. **Resampling** — SMOTE (synthetic minority oversampling) on the training folds only;
   with 15% prevalence the gain is typically modest but measurable.
3. **Threshold tuning** — move the decision threshold off 0.5 to maximise F2 / recall at
   an acceptable precision; requires validation-set probability calibration.

Given the moderate imbalance, (1) + (3) are expected to suffice; SMOTE is evaluated but
not assumed necessary.

## 3. Candidate Model Architectures

Following scikit-learn's classifier-comparison literature and clinical-tabular benchmarks
(e.g. Couronné, Probst & Boulesteix, 2016), I shortlisted five models spanning the usual
spectrum — from fully interpretable to highest-capacity:

| Model | Rationale | Expected behaviour on this data |
|---|---|---|
| Logistic Regression | Interpretable clinical baseline; coefficients map to risk factors | Strong baseline; glucose/BMI/family history carry documented monotone effects |
| k-Nearest Neighbours | Non-parametric, no training assumptions; needs scaling | Sensitive to the 1-D feature correlations; often mid-pack |
| Decision Tree | Fully interpretable rules (clinical auditability) | Overfits alone; useful as the intuition base for ensembles |
| Random Forest | Bagged trees; the usual safe pick for tabular data | Usually top-tier; low tuning cost (Couronné et al. found RF ≥ LR on most clinical sets) |
| Gradient Boosting (HistGradientBoosting / XGBoost-style) | State of the art on small-to-medium tabular data | Likely best raw performance; needs regularisation to avoid overfitting 150 positives |

**Minimum requirement check**: the course mandates evaluating **≥ 3 models** and comparing
them; this review motivates 5, of which at least 3 will be carried into Sprint 4 with a
formal comparison table.

## 4. Feature Engineering Techniques from the Literature

- **Interaction terms**: BMI × glucose interaction is clinically documented (the metabolic
  syndrome pathway); a tree model captures it natively, a linear model needs an explicit
  product term.
- **Binning / risk banding**: WHO glucose bands (normal / pre-diabetic ≥ 126 mg/dL flagged
  in the dataset constraints) can be encoded as ordinal features for interpretability.
- **Physical-activity inverse encoding**: activity frequency reduces risk — trees learn
  the split direction automatically; linear models benefit from sign alignment.
- **Feature selection**: with only 7 features, aggressive selection is unnecessary;
  permutation importance / SHAP are used for **explanation**, not selection (Lundberg &
  Lee, 2017).

## 5. Evaluation Metrics

Accuracy is misleading at 15% prevalence — a classifier that predicts "negative" for
everyone scores 85% without learning anything. Metrics used in the imbalanced-screening
literature:

| Metric | Why it fits this project |
|---|---|
| **Recall (Sensitivity)** on positive class | Primary clinical goal: don't miss cases |
| **Precision** | Controls unnecessary follow-ups |
| **F1 / F2 score** | F2 weights recall higher — aligned with screening asymmetry |
| **ROC-AUC** | Threshold-independent ranking quality; 0.5 = random baseline |
| **PR-AUC** | More informative than ROC-AUC under imbalance; baseline = prevalence (0.15) |
| **Confusion matrix** | Required per-sprint artefact; makes FP/FN trade-off explicit |

**Primary metric: PR-AUC (average precision), with F2 and recall at a fixed precision
floor as secondary gates.** The reasoning: PR-AUC ignores the true-negative mass that
inflates ROC-AUC under imbalance, and its random baseline sits at the prevalence (0.15)
rather than 0.5, so improvements are easier to read. ROC-AUC is still reported for
comparability with published studies.

## 6. Synthesis → Project Approach

1. **Pipeline**: `StandardScaler` (where needed) → optional SMOTE → model, wrapped in
   `sklearn.pipeline.Pipeline`; stratified 5-fold CV for all comparisons.
2. **Models carried forward**: Logistic Regression (baseline), Random Forest,
   HistGradientBoosting; Decision Tree and k-NN stay in as ablation points — three
   serious contenders plus two reference points clears the ≥ 3-model requirement with
   room to spare.
3. **Tuning plan (Sprint 5)**: `class_weight`/`C` grid for LR; `n_estimators`,
   `max_depth`, `min_samples_leaf` for RF; `learning_rate`, `max_leaf_nodes`,
   `l2_regularisation` for HGB.
4. **Reproducibility**: every experiment logs a confusion matrix plus PR/ROC curves;
   `random_state` fixed throughout (Python 3.11, scikit-learn 1.9).

## References

- Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic
  minority over-sampling technique. *JAIR*, 16, 321–357.
- Couronné, R., Probst, P., & Boulesteix, A.-L. (2016). Random forest versus logistic
  regression: a large-scale benchmark experiment. *BMC Bioinformatics*, 17, 268.
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical
  Learning* (2nd ed.). Springer.
- He, H., & Garcia, E. A. (2009). Learning from imbalanced data. *IEEE TKDE*, 21(9),
  1263–1284.
- Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining:
  Formulation, detection, and avoidance. *ACM TKDD*, 6(4), 1–21.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model
  predictions. *NeurIPS 30*.
- World Health Organization (2021). *Classification of diabetes mellitus*. Geneva: WHO.
