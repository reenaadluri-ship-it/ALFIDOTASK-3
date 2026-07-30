# Model Fairness, Bias & Explainability Report

**Model:** Gradient Boosting Classifier  
**Dataset:** UCI Adult Income (32,561 samples, 24.1% positive rate)  
**Task:** Binary classification — predict whether annual income exceeds $50K  
**Sensitive attributes examined:** `sex`, `race`

---

## 1. Model Performance (Baseline)

| Metric | Value |
|--------|-------|
| Accuracy | 87.4% |
| ROC-AUC | 92.9% |
| Precision (>50K) | 78% |
| Recall (>50K) | 66% |

The model performs well overall but shows a notable recall gap on the positive class (>50K), which has downstream implications for fairness — groups under-represented in the training data will be disproportionately misclassified.

---

## 2. Feature Importance

### 2a. Impurity-Based (MDI) & Permutation Importance

The top predictors are consistent across both methods:

| Rank | Feature | Notes |
|------|---------|-------|
| 1 | `relationship` | Encodes marital/family role — correlated with sex |
| 2 | `age` | Continuous; strong monotone effect |
| 3 | `education_num` | Years of education |
| 4 | `capital_gain` | Sparse but highly predictive |
| 5 | `occupation` | Categorical; proxy for race/sex |
| 6 | `hours_per_week` | Labour market participation |
| 7 | `marital_status` | Correlated with sex |
| 8 | `sex` | Direct sensitive attribute — **7th most important** |
| 9 | `capital_loss` | |
| 10 | `race` | Direct sensitive attribute — **10th most important** |

Both `sex` and `race` contribute directly to predictions, which is a key fairness concern. Beyond direct contribution, `relationship`, `marital_status`, and `occupation` act as **proxy features** — features that are not protected attributes themselves but are highly correlated with them.

---

## 3. SHAP Analysis (Global & Local)

### 3a. Global Summary (Beeswarm)

The SHAP beeswarm confirms that:
- **`relationship`** has the largest spread — being a "Husband" pushes predictions strongly toward >50K (a male-coded role).
- **`capital_gain`** has extremely high SHAP magnitude for a small number of individuals.
- **`age`** shows a clean positive monotone relationship.
- **`sex`** has a positive SHAP direction for Male, meaning the model explicitly uses sex as a positive signal for higher income.

### 3b. SHAP Dependence Plots

- `relationship` vs `age`: Older married males receive compounding positive SHAP contributions.
- `age`: Near-linear effect up to ~50, plateaus after — consistent with real career trajectories.

### 3c. Local (Waterfall) Explanations

Individual explanations reveal case-by-case reasoning. For a high-confidence >50K prediction, top positive contributors are typically `relationship=Husband`, high `age`, and white-collar `occupation`. For a <=50K prediction, low `education_num`, part-time `hours_per_week`, and `sex=Female` are the leading negative contributors.

---

## 4. LIME Analysis (Local Explanations)

LIME corroborates SHAP at the individual level. Three representative cases were examined:

| Case | p(>50K) | Dominant factors |
|------|---------|-----------------|
| High-confidence >50K | ~0.97 | Husband, age 52, exec-managerial, capital_gain>0 |
| High-confidence <=50K | ~0.02 | Female, part-time hours, low education |
| Borderline | ~0.50 | Competing signals from education vs. occupation |

LIME explanations are consistent with SHAP — both point to the same features as decision drivers — which increases confidence in the interpretation.

---

## 5. Bias / Fairness Analysis

### 5a. Metrics by Sex

| Group | N | Actual pos. rate | Predicted pos. rate | Accuracy | TPR | FPR |
|-------|---|-----------------|-------------------|----------|-----|-----|
| Male | 4,355 | 30.4% | 26.3% | 84.0% | 0.670 | 0.086 |
| Female | 2,158 | 11.4% | 8.8% | 94.3% | 0.633 | 0.018 |

### 5b. Metrics by Race

| Group | N | Actual pos. rate | Predicted pos. rate | TPR | FPR |
|-------|---|-----------------|-------------------|-----|-----|
| White | 5,533 | 25.5% | 21.9% | 0.671 | 0.065 |
| Black | 662 | 14.1% | 9.8% | 0.581 | 0.019 |
| Asian-Pac-Islander | 200 | 26.0% | 24.0% | 0.635 | 0.101 |
| Amer-Indian-Eskimo | 73 | 12.3% | 6.9% | 0.444 | 0.016 |
| Other | 45 | 8.9% | 8.9% | 1.000 | 0.000 |

### 5c. Disparate Impact (4/5 Rule)

Disparate Impact (DI) = Predicted positive rate of group ÷ rate of privileged group.  
**DI < 0.80 triggers an adverse impact flag.**

| Comparison | DI | Flag |
|-----------|-----|------|
| Female vs. Male | **0.33** | ⚠ Severe |
| Black vs. White | **0.45** | ⚠ Severe |
| Amer-Indian-Eskimo vs. White | **0.31** | ⚠ Severe |
| Asian-Pac-Islander vs. White | 1.09 | ✓ |

The model predicts a positive outcome for females at **only 33%** the rate it does for males, far below the 80% threshold. Black and American-Indian groups are similarly disadvantaged.

### 5d. Equalised Odds

Equalised odds requires equal TPR and FPR across groups.

**Sex gaps:**
- TPR gap (Female vs Male): 0.037 — small but present
- FPR gap: 0.068 — females have a much lower false positive rate, meaning the model is conservative in predicting high income for women even when they would qualify

**Race gaps:**
- TPR gap (Amer-Indian-Eskimo vs White): 0.227 — the model misses 23% more true positives in this group
- TPR gap (Black vs White): 0.090

### 5e. Calibration

Calibration curves by sex are nearly identical in shape — the model is well-calibrated for both groups — which means the bias is structural (the training data encodes real historical inequalities) rather than a calibration artifact.

---

## 6. Root Cause of Bias

| Source | Mechanism |
|--------|-----------|
| Historical underrepresentation | Women and minorities earn >50K at lower historical rates; the model learns these as ground truth |
| Proxy features | `relationship` (Husband/Wife), `occupation`, `marital_status` are correlated with sex and race |
| Direct feature use | `sex` and `race` are included in the feature set and used directly |
| Class imbalance within groups | The model optimises overall accuracy; minority group errors are less penalised |

---

## 7. Mitigation Recommendations

### Pre-processing (Data Level)

| Technique | Description | Priority |
|-----------|-------------|----------|
| **Remove direct sensitive features** | Drop `sex` and `race` from the feature matrix | High |
| **Reweighting** | Assign higher sample weights to under-represented groups during training via `sklearn`'s `sample_weight` | High |
| **Resampling** | Oversample minority-group positive-class examples (SMOTE-NC for mixed data) | Medium |
| **Proxy feature audit** | Evaluate whether `relationship` and `marital_status` should be dropped or transformed | High |

### In-processing (Model Level)

| Technique | Description | Library |
|-----------|-------------|---------|
| **Fairness constraints (Equalized Odds)** | Add fairness penalty to the loss function | `fairlearn` (`ExponentiatedGradient`) |
| **Adversarial debiasing** | Train an adversary to prevent the model from using sensitive signals | `aif360` |
| **Threshold calibration per group** | Set separate decision thresholds for each group to equalise TPR | `fairlearn` post-processing |
| **Fair representation learning** | Learn embeddings that remove demographic information | Custom / `aif360` |

### Post-processing (Decision Level)

| Technique | Description |
|-----------|-------------|
| **Per-group threshold optimisation** | Choose thresholds that equalise FPR or TPR; implement with `fairlearn.postprocessing.ThresholdOptimizer` |
| **Reject option classification** | For borderline predictions (p ≈ 0.5), favour the disadvantaged group |
| **Calibrated score adjustment** | Re-scale predicted probabilities per group to correct for historical bias |

### Process / Governance

1. **Fairness KPIs in monitoring** — track DI, TPR gap, and FPR gap per group in production, with alerts when they cross thresholds.
2. **Diverse and balanced training data** — audit data collection pipelines for selection bias.
3. **Regular re-evaluation** — retrain on updated data annually to avoid drift as societal conditions change.
4. **Human-in-the-loop for borderline cases** — flag predictions near the decision boundary for manual review, especially for high-stakes outcomes.
5. **Transparency** — provide LIME/SHAP explanations to decision-makers so they can spot proxy discrimination.

---

## 8. Prioritised Action Plan

```
Phase 1 (Immediate – no retraining needed)
  ├── Deploy per-group threshold optimisation (ThresholdOptimizer)
  └── Remove sex and race from feature set, retrain

Phase 2 (Short-term – 1–2 sprints)
  ├── Apply sample reweighting by group × class
  ├── Audit and remove/transform proxy features (relationship, marital_status)
  └── Re-evaluate DI and equalised odds; target DI ≥ 0.8 for all groups

Phase 3 (Medium-term)
  ├── Integrate fairness constraints (ExponentiatedGradient with EqualizedOdds)
  ├── Add fairness metrics to CI/CD pipeline
  └── Set up ongoing monitoring dashboard
```

---

## 9. Trade-offs

Fairness interventions generally reduce overall accuracy slightly. Expected trade-offs:

| Intervention | Accuracy impact | Fairness gain |
|-------------|----------------|---------------|
| Drop sex/race | ~0% | Removes direct use, proxies remain |
| Reweighting | −0.5 to −2% | Moderate DI improvement |
| ThresholdOptimizer (EqOdds) | −1 to −3% | Strong TPR equalisation |
| Full fairness constraints | −2 to −5% | Best overall fairness |

The appropriate trade-off depends on the application context and regulatory requirements. In credit or hiring decisions, regulators (e.g., EEOC, CFPB) typically require DI ≥ 0.80 regardless of accuracy cost.

---

## 10. Deliverables Summary

| File | Description |
|------|-------------|
| `fairness_analysis.py` | Full Python script — data, model, SHAP, LIME, bias metrics |
| `plots/01_feature_importance.png` | MDI feature importance |
| `plots/02_permutation_importance.png` | Permutation importance (test set) |
| `plots/03_shap_beeswarm.png` | SHAP beeswarm (global) |
| `plots/04_shap_bar.png` | SHAP mean absolute value bar chart |
| `plots/05_shap_dep_*.png` | SHAP dependence plots (top features) |
| `plots/06_shap_waterfall.png` | SHAP waterfall (local, single instance) |
| `plots/07_lime_case*.png` | LIME local explanations (3 cases) |
| `plots/08–09_bias_pred_rate_*.png` | Predicted positive rate by sex/race |
| `plots/10–11_di_*.png` | Disparate impact charts |
| `plots/12_equalised_odds.png` | TPR/FPR by group |
| `plots/13_calibration_sex.png` | Calibration curves by sex |
| `plots/14_shap_by_sex.png` | SHAP distribution split by sex |
| `bias_mitigation_writeup.md` | This report |
