# =============================================================================
# Model Fairness, Bias & Explainability Analysis
# Dataset: UCI Adult Income (predict >50K salary)
# Sensitive attributes: sex, race
# Techniques: SHAP (global + local), LIME (local), fairness metrics
# =============================================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, classification_report,
                             roc_auc_score, confusion_matrix)
from sklearn.inspection import permutation_importance

import shap
import lime
import lime.lime_tabular

# ── output folders ────────────────────────────────────────────────────────────
OUT     = Path("plots")
OUT_TXT = Path("output")
OUT.mkdir(exist_ok=True)
OUT_TXT.mkdir(exist_ok=True)

# ── logging helper (console + file) ──────────────────────────────────────────
_rf = open(OUT_TXT / "results.txt", "w", encoding="utf-8")

def log(text=""):
    print(text)
    _rf.write(str(text) + "\n")
    _rf.flush()

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.dpi": 110, "axes.titlesize": 13})

# =============================================================================
# 1. LOAD & PREPARE DATA
# =============================================================================
log("=" * 65)
log("1. Loading Adult Income dataset ...")
log("=" * 65)

col_names = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income"
]

url = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
       "adult/adult.data")
try:
    df = pd.read_csv(url, header=None, names=col_names,
                     na_values=" ?", skipinitialspace=True)
    log(f"   Downloaded from UCI - {len(df):,} rows")
except Exception:
    log("   Network unavailable - generating synthetic data ...")
    rng = np.random.default_rng(42)
    n = 5_000
    df = pd.DataFrame({
        "age": rng.integers(18, 75, n),
        "workclass": rng.choice(["Private","Self-emp-not-inc","Self-emp-inc",
             "Federal-gov","Local-gov","State-gov","Without-pay"], n),
        "fnlwgt": rng.integers(10_000, 1_000_000, n),
        "education": rng.choice(["Bachelors","Some-college","11th","HS-grad",
             "Prof-school","Assoc-acdm","Assoc-voc","9th","7th-8th","12th",
             "Masters","1st-4th","10th","Doctorate","5th-6th","Preschool"], n),
        "education_num": rng.integers(1, 16, n),
        "marital_status": rng.choice(["Married-civ-spouse","Divorced",
             "Never-married","Separated","Widowed","Married-spouse-absent",
             "Married-AF-spouse"], n),
        "occupation": rng.choice(["Tech-support","Craft-repair","Other-service",
             "Sales","Exec-managerial","Prof-specialty","Handlers-cleaners",
             "Machine-op-inspct","Adm-clerical","Farming-fishing",
             "Transport-moving","Priv-house-serv","Protective-serv",
             "Armed-Forces"], n),
        "relationship": rng.choice(["Wife","Own-child","Husband",
             "Not-in-family","Other-relative","Unmarried"], n),
        "race": rng.choice(["White","Black","Asian-Pac-Islander",
             "Amer-Indian-Eskimo","Other"], n, p=[0.86,0.09,0.03,0.01,0.01]),
        "sex": rng.choice(["Male","Female"], n, p=[0.67,0.33]),
        "capital_gain": rng.integers(0, 100_000, n),
        "capital_loss": rng.integers(0, 4_000, n),
        "hours_per_week": rng.integers(1, 99, n),
        "native_country": rng.choice(["United-States","Cuba","Jamaica","India",
             "Mexico","South","Japan","Greece","England","Germany",
             "Philippines","Italy","Poland","Vietnam","Portugal",
             "Ireland","France"], n),
        "income": rng.choice(["<=50K",">50K"], n, p=[0.76,0.24])
    })

df.dropna(inplace=True)
df["income"] = df["income"].str.strip().str.replace(".", "", regex=False)
df["target"] = (df["income"] == ">50K").astype(int)

log(f"   Clean rows : {len(df):,}")
log(f"   >50K rate  : {df['target'].mean():.1%}")

# =============================================================================
# 2. FEATURE ENGINEERING
# =============================================================================
log("")
log("2. Feature engineering ...")

SENSITIVE = ["sex", "race"]
DROP_COLS  = ["income", "target", "fnlwgt", "native_country", "education"]

feature_df = df.drop(columns=DROP_COLS)
cat_cols = feature_df.select_dtypes("object").columns.tolist()
encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    feature_df[col] = le.fit_transform(feature_df[col].astype(str))
    encoders[col] = le

feature_names = feature_df.columns.tolist()
X = feature_df.values
y = df["target"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

test_idx = np.arange(len(df))
_, test_idx_split = train_test_split(
    test_idx, test_size=0.2, random_state=42, stratify=y)
df_test_raw = df.iloc[test_idx_split].reset_index(drop=True)

log(f"   Train : {len(X_train):,}  |  Test : {len(X_test):,}")
log(f"   Features used : {feature_names}")

# =============================================================================
# 3. TRAIN MODEL
# =============================================================================
log("")
log("3. Training Gradient Boosting Classifier ...")

model = GradientBoostingClassifier(
    n_estimators=200, max_depth=4, learning_rate=0.1,
    subsample=0.8, random_state=42)
model.fit(X_train, y_train)

y_pred  = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)

log(f"   Accuracy : {acc:.4f}")
log(f"   ROC-AUC  : {auc:.4f}")
log("")
log("   Classification Report (test set):")
report = classification_report(y_test, y_pred, target_names=["<=50K", ">50K"])
log(report)

# save classification report to file
with open(OUT_TXT / "classification_report.txt", "w", encoding="utf-8") as f:
    f.write(f"Accuracy : {acc:.4f}\n")
    f.write(f"ROC-AUC  : {auc:.4f}\n\n")
    f.write("Classification Report\n")
    f.write("=" * 50 + "\n")
    f.write(report)
log("   Saved output/classification_report.txt")

# =============================================================================
# 4. FEATURE IMPORTANCE
# =============================================================================
log("")
log("4. Computing feature importances ...")

fi = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=False)
log("")
log("   MDI Feature Importance (top to bottom):")
log(fi.round(4).to_string())
fi.to_csv(OUT_TXT / "feature_importance_mdi.csv", header=["importance"])
log("   Saved output/feature_importance_mdi.csv")

# plot
fi_plot = fi.sort_values()
fig, ax = plt.subplots(figsize=(9, 6))
colors = ["#e74c3c" if f in SENSITIVE else "#3498db" for f in fi_plot.index]
fi_plot.plot.barh(ax=ax, color=colors)
ax.set_title("Global Feature Importance (Gradient Boosting - MDI)")
ax.set_xlabel("Mean Decrease in Impurity")
red_p  = mpatches.Patch(color="#e74c3c", label="Sensitive attribute")
blue_p = mpatches.Patch(color="#3498db", label="Regular feature")
ax.legend(handles=[red_p, blue_p], loc="lower right")
plt.tight_layout()
fig.savefig(OUT / "01_feature_importance.png")
plt.close(fig)
log("   Saved plots/01_feature_importance.png")

# permutation importance
perm = permutation_importance(model, X_test, y_test,
                               n_repeats=15, random_state=42, n_jobs=-1)
perm_df = pd.DataFrame({
    "feature": feature_names,
    "importance_mean": perm.importances_mean,
    "importance_std":  perm.importances_std
}).sort_values("importance_mean", ascending=False)

log("")
log("   Permutation Importance (test set):")
log(perm_df.round(4).to_string(index=False))
perm_df.to_csv(OUT_TXT / "permutation_importance.csv", index=False)
log("   Saved output/permutation_importance.csv")

fig, ax = plt.subplots(figsize=(9, 6))
perm_plot = perm_df.sort_values("importance_mean")
colors2 = ["#e74c3c" if f in SENSITIVE else "#2ecc71" for f in perm_plot["feature"]]
ax.barh(perm_plot["feature"], perm_plot["importance_mean"],
        xerr=perm_plot["importance_std"], color=colors2, capsize=3)
ax.set_title("Permutation Importance (test set)")
ax.set_xlabel("Mean accuracy decrease")
ax.legend(handles=[red_p, mpatches.Patch(color="#2ecc71", label="Regular feature")],
          loc="lower right")
plt.tight_layout()
fig.savefig(OUT / "02_permutation_importance.png")
plt.close(fig)
log("   Saved plots/02_permutation_importance.png")

# =============================================================================
# 5. SHAP
# =============================================================================
log("")
log("5. SHAP analysis ...")

explainer_shap = shap.TreeExplainer(model)

sample_n = min(500, len(X_test))
rng_s = np.random.default_rng(0)
idx_s  = rng_s.choice(len(X_test), sample_n, replace=False)
X_sample = X_test[idx_s]
y_sample = y_test[idx_s]

shap_values = explainer_shap.shap_values(X_sample)

# mean |SHAP| per feature
shap_importance = pd.Series(
    np.abs(shap_values).mean(axis=0), index=feature_names
).sort_values(ascending=False)

log("")
log("   Mean |SHAP| per feature:")
log(shap_importance.round(4).to_string())
shap_importance.to_csv(OUT_TXT / "shap_importance.csv", header=["mean_abs_shap"])
log("   Saved output/shap_importance.csv")

# beeswarm
fig, ax = plt.subplots(figsize=(10, 7))
shap.summary_plot(shap_values, X_sample, feature_names=feature_names,
                  show=False, plot_size=None)
plt.title("SHAP Summary - Beeswarm (>50K prediction)")
plt.tight_layout()
fig.savefig(OUT / "03_shap_beeswarm.png")
plt.close(fig)
log("   Saved plots/03_shap_beeswarm.png")

# bar
fig, ax = plt.subplots(figsize=(9, 6))
shap.summary_plot(shap_values, X_sample, feature_names=feature_names,
                  plot_type="bar", show=False, plot_size=None)
plt.title("SHAP Global Feature Importance (mean |SHAP value|)")
plt.tight_layout()
fig.savefig(OUT / "04_shap_bar.png")
plt.close(fig)
log("   Saved plots/04_shap_bar.png")

# dependence plots
top2 = shap_importance.nlargest(2).index.tolist()
for feat in top2:
    fi_idx = feature_names.index(feat)
    fig, ax = plt.subplots(figsize=(7, 5))
    shap.dependence_plot(fi_idx, shap_values, X_sample,
                         feature_names=feature_names,
                         interaction_index="auto", show=False, ax=ax)
    ax.set_title(f"SHAP Dependence: {feat}")
    plt.tight_layout()
    fig.savefig(OUT / f"05_shap_dep_{feat}.png")
    plt.close(fig)
    log(f"   Saved plots/05_shap_dep_{feat}.png")

# waterfall (local)
local_idx = 0
sv_obj = explainer_shap(X_sample[local_idx:local_idx+1])
fig, ax = plt.subplots(figsize=(10, 5))
shap.plots.waterfall(sv_obj[0], show=False)
plt.title(f"SHAP Waterfall - Individual #{local_idx} "
          f"(true: {'> 50K' if y_sample[local_idx] else '<= 50K'})")
plt.tight_layout()
fig.savefig(OUT / "06_shap_waterfall.png")
plt.close(fig)
log("   Saved plots/06_shap_waterfall.png")

# save per-instance SHAP values for sample
shap_df = pd.DataFrame(shap_values, columns=feature_names)
shap_df.to_csv(OUT_TXT / "shap_values_sample.csv", index=False)
log("   Saved output/shap_values_sample.csv  (500-sample SHAP values)")

# =============================================================================
# 6. LIME
# =============================================================================
log("")
log("6. LIME analysis ...")

lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=X_train,
    feature_names=feature_names,
    class_names=["<=50K", ">50K"],
    mode="classification",
    discretize_continuous=True,
    random_state=42
)

proba_sample = model.predict_proba(X_sample)[:, 1]
high_i   = int(np.argmax(proba_sample))
low_i    = int(np.argmin(proba_sample))
border_i = int(np.argmin(np.abs(proba_sample - 0.5)))

lime_cases = [
    (high_i,   "High-confidence >50K"),
    (low_i,    "High-confidence <=50K"),
    (border_i, "Borderline (~50%)"),
]

lime_records = []
for case_idx, (li, title) in enumerate(lime_cases, 1):
    exp = lime_explainer.explain_instance(
        X_sample[li], model.predict_proba,
        num_features=10, num_samples=1000)

    # save explanation as CSV
    exp_list = exp.as_list(label=1)
    case_df  = pd.DataFrame(exp_list, columns=["feature_condition", "weight"])
    case_df.insert(0, "case", title)
    case_df.insert(1, "p_gt50k", round(float(proba_sample[li]), 4))
    case_df.insert(2, "true_label", ">50K" if y_sample[li] else "<=50K")
    lime_records.append(case_df)

    # plot
    fig = exp.as_pyplot_figure(label=1)
    fig.suptitle(f"LIME - {title}\np(>50K)={proba_sample[li]:.2f}  "
                 f"true={'> 50K' if y_sample[li] else '<= 50K'}", fontsize=11)
    fig.set_size_inches(10, 5)
    plt.tight_layout()
    fig.savefig(OUT / f"07_lime_case{case_idx}.png")
    plt.close(fig)
    log(f"   Saved plots/07_lime_case{case_idx}.png  ({title})")

lime_all = pd.concat(lime_records, ignore_index=True)
lime_all.to_csv(OUT_TXT / "lime_explanations.csv", index=False)
log("   Saved output/lime_explanations.csv")
log("")
log("   LIME top feature weights per case:")
log(lime_all.to_string(index=False))

# =============================================================================
# 7. BIAS / FAIRNESS ANALYSIS
# =============================================================================
log("")
log("7. Bias / Fairness analysis ...")

def fairness_metrics(df_raw, y_true, y_pred, y_proba, group_col):
    records = []
    for g in sorted(df_raw[group_col].unique()):
        mask = (df_raw[group_col] == g).values
        if mask.sum() < 20:
            continue
        yt, yp, ypr = y_true[mask], y_pred[mask], y_proba[mask]
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0,1]).ravel()
        tpr  = tp/(tp+fn) if (tp+fn) else np.nan
        fpr  = fp/(fp+tn) if (fp+tn) else np.nan
        ppv  = tp/(tp+fp) if (tp+fp) else np.nan
        acc_ = (tp+tn)/len(yt)
        auc_ = roc_auc_score(yt, ypr) if len(np.unique(yt)) > 1 else np.nan
        records.append(dict(group=g, n=mask.sum(),
                            pos_rate=round(yt.mean(),4),
                            pred_pos_rate=round(yp.mean(),4),
                            accuracy=round(acc_,4), auc=round(auc_,4),
                            tpr=round(tpr,4), fpr=round(fpr,4),
                            precision=round(ppv,4)))
    return pd.DataFrame(records).set_index("group")

results_sex  = fairness_metrics(df_test_raw, y_test, y_pred, y_proba, "sex")
results_race = fairness_metrics(df_test_raw, y_test, y_pred, y_proba, "race")

log("")
log("   -- Fairness metrics by SEX --")
log(results_sex.to_string())
log("")
log("   -- Fairness metrics by RACE --")
log(results_race.to_string())

results_sex.to_csv(OUT_TXT  / "fairness_by_sex.csv")
results_race.to_csv(OUT_TXT / "fairness_by_race.csv")
log("")
log("   Saved output/fairness_by_sex.csv")
log("   Saved output/fairness_by_race.csv")

# disparate impact
def disparate_impact(df_results, privileged):
    rate = df_results.loc[privileged, "pred_pos_rate"]
    return (df_results["pred_pos_rate"] / rate).rename("disparate_impact").round(4)

di_sex  = disparate_impact(results_sex,  "Male")
di_race = disparate_impact(results_race, "White")

log("")
log("   Disparate Impact (DI) - SEX  [threshold 0.8]:")
log(di_sex.to_string())
log("")
log("   Disparate Impact (DI) - RACE [threshold 0.8]:")
log(di_race.to_string())

di_sex.to_csv(OUT_TXT  / "disparate_impact_sex.csv",  header=True)
di_race.to_csv(OUT_TXT / "disparate_impact_race.csv", header=True)
log("   Saved output/disparate_impact_sex.csv  &  disparate_impact_race.csv")

# equalised odds
def eq_odds_gap(df_results, privileged):
    df = df_results.copy()
    df["tpr_gap"] = (df["tpr"] - df.loc[privileged,"tpr"]).abs().round(4)
    df["fpr_gap"] = (df["fpr"] - df.loc[privileged,"fpr"]).abs().round(4)
    return df[["tpr","fpr","tpr_gap","fpr_gap"]]

eq_sex  = eq_odds_gap(results_sex,  "Male")
eq_race = eq_odds_gap(results_race, "White")

log("")
log("   Equalised Odds gaps - SEX:")
log(eq_sex.to_string())
log("")
log("   Equalised Odds gaps - RACE:")
log(eq_race.to_string())

eq_sex.to_csv(OUT_TXT  / "equalised_odds_sex.csv")
eq_race.to_csv(OUT_TXT / "equalised_odds_race.csv")
log("   Saved output/equalised_odds_sex.csv  &  equalised_odds_race.csv")

# =============================================================================
# 8. BIAS PLOTS
# =============================================================================
log("")
log("8. Plotting bias charts ...")

def plot_metric_bars(df_res, metric, title, fname, threshold=None, color="#5b72e8"):
    fig, ax = plt.subplots(figsize=(9, 4))
    vals = df_res[metric].sort_values()
    bars = ax.barh(vals.index.astype(str), vals.values, color=color, edgecolor="white")
    if threshold is not None:
        ax.axvline(threshold, color="red", linestyle="--", linewidth=1.5,
                   label=f"Threshold = {threshold}")
        ax.legend()
    ax.set_title(title)
    ax.set_xlabel(metric)
    for bar, val in zip(bars, vals.values):
        ax.text(val + 0.005, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=9)
    plt.tight_layout()
    fig.savefig(OUT / fname)
    plt.close(fig)

plot_metric_bars(results_sex,  "pred_pos_rate",
                 "Predicted Positive Rate by Sex",   "08_bias_pred_rate_sex.png")
plot_metric_bars(results_race, "pred_pos_rate",
                 "Predicted Positive Rate by Race",  "09_bias_pred_rate_race.png")
plot_metric_bars(
    di_sex.reset_index().rename(columns={"disparate_impact":"di","sex":"group"}).set_index("group"),
    "di", "Disparate Impact by Sex  (red = 0.8 threshold)",
    "10_di_sex.png", threshold=0.8, color="#e67e22")
plot_metric_bars(
    di_race.reset_index().rename(columns={"disparate_impact":"di","race":"group"}).set_index("group"),
    "di", "Disparate Impact by Race  (red = 0.8 threshold)",
    "11_di_race.png", threshold=0.8, color="#e67e22")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, col, label in zip(axes, ["tpr","fpr"],["True Positive Rate","False Positive Rate"]):
    for res, name, color in [(results_sex,"sex","#3498db"),(results_race,"race","#e74c3c")]:
        ax.bar([f"{g}\n({name})" for g in res.index], res[col], color=color, alpha=0.75)
    ax.set_title(label + " by Group")
    ax.set_ylabel(label)
    ax.tick_params(axis="x", labelsize=7)
plt.suptitle("Equalised Odds Check", fontsize=13, fontweight="bold")
plt.tight_layout()
fig.savefig(OUT / "12_equalised_odds.png")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, grp in zip(axes, ["Male","Female"]):
    mask  = (df_test_raw["sex"] == grp).values
    bins  = np.linspace(0, 1, 11)
    mid   = (bins[:-1] + bins[1:]) / 2
    frac  = [y_test[mask & (y_proba >= lo) & (y_proba < hi)].mean()
             for lo, hi in zip(bins[:-1], bins[1:])]
    ax.plot(mid, mid, "k--", label="Perfect")
    ax.plot(mid, frac, "o-", label=grp)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title(f"Calibration - {grp}")
    ax.legend()
plt.suptitle("Calibration Curves by Sex", fontsize=13, fontweight="bold")
plt.tight_layout()
fig.savefig(OUT / "13_calibration_sex.png")
plt.close(fig)

sex_encoded = encoders["sex"].transform(df_test_raw["sex"].astype(str))
shap_sex_male   = shap_values[sex_encoded[idx_s] == encoders["sex"].transform(["Male"])[0]]
shap_sex_female = shap_values[sex_encoded[idx_s] == encoders["sex"].transform(["Female"])[0]]

fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
for ax, sv, label, color in [
        (axes[0], shap_sex_male,   "Male",   "#2980b9"),
        (axes[1], shap_sex_female, "Female", "#8e44ad")]:
    top_idx = np.argsort(np.abs(sv).mean(axis=0))[-10:]
    df_v = pd.DataFrame(sv[:, top_idx], columns=[feature_names[i] for i in top_idx])
    df_v.boxplot(ax=ax, vert=False, patch_artist=True,
                 boxprops=dict(facecolor=color, alpha=0.5))
    ax.set_title(f"SHAP distribution - {label}")
    ax.set_xlabel("SHAP value")
plt.suptitle("SHAP Values by Sex (top 10 features)", fontsize=13, fontweight="bold")
plt.tight_layout()
fig.savefig(OUT / "14_shap_by_sex.png")
plt.close(fig)
log("   Saved bias charts (08-14)")

# =============================================================================
# 9. FINAL SUMMARY
# =============================================================================
log("")
log("=" * 65)
log("FINAL SUMMARY")
log("=" * 65)
log(f"  Model        : GradientBoostingClassifier")
log(f"  Dataset      : Adult Income ({len(df):,} samples)")
log(f"  Accuracy     : {acc:.4f}")
log(f"  ROC-AUC      : {auc:.4f}")
log("")
log("  Disparate Impact (DI) - SEX:")
for grp, val in di_sex.items():
    flag = "BELOW 0.8 - BIASED" if val < 0.8 else "OK"
    log(f"    {grp:<25} DI = {val:.4f}  [{flag}]")
log("")
log("  Disparate Impact (DI) - RACE:")
for grp, val in di_race.items():
    flag = "BELOW 0.8 - BIASED" if val < 0.8 else "OK"
    log(f"    {grp:<25} DI = {val:.4f}  [{flag}]")
log("")
log("  Output files saved to:")
log(f"    Plots  -> {OUT.resolve()}/")
log(f"    Tables -> {OUT_TXT.resolve()}/")
log("")
log("  output/ contents:")
for f in sorted(OUT_TXT.iterdir()):
    log(f"    {f.name}")
log("")
log("Done.")

_rf.close()
