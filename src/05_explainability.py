"""
Step 5 - Explainable AI: SHAP and LIME.

Model choice: for each feature set the tree ensemble (Random Forest, Extra Trees or
Gradient Boosting) with the highest mean 5-fold CV F1 is explained. Tree ensembles
were among the best performers and allow SHAP's exact, fast TreeExplainer.

What this script does:
  1. SHAP (global): mean |SHAP value| per feature on 2,000 test records, plus a beeswarm
     plot showing how high/low feature values push predictions towards phishing.
  2. SHAP vs leakage: compares which features dominate on set A (all features) versus the
     URL-only sets C and D.
  3. LIME (local): explains three individual test websites from set C - a correctly
     detected phishing site, a correctly accepted legitimate site and a misclassified site.
  4. SHAP vs LIME agreement: for 100 test records, the overlap (Jaccard index) of the
     top-5 features chosen by each method, and the time each method needs per record.

SHAP values are expressed towards the PHISHING class: positive = pushes towards phishing.

Run from the project folder:  python src/05_explainability.py
"""
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
MODELS = ROOT / "models"
SEED = 42
TREE_MODELS = ["Random Forest", "Extra Trees", "Gradient Boosting"]
SET_LABELS = {"A_all": "A (all features)", "B_no_URLSimilarityIndex": "B (no URLSimilarityIndex)",
              "C_url_only": "C (URL-only)", "D_url_only_no_https": "D (URL-only, no IsHTTPS)"}

train = pd.read_csv(PROC / "train.csv")
test = pd.read_csv(PROC / "test.csv")
y_train, y_test = train.pop("label"), test.pop("label")
feature_sets = json.loads((PROC / "feature_sets.json").read_text())
results = pd.read_csv(TAB / "04_test_results.csv")
rng = np.random.default_rng(SEED)
sample_idx = rng.choice(len(test), size=2000, replace=False)


def phishing_shap(model, X):
    """SHAP values (n_samples, n_features) towards the phishing class (label 0)."""
    sv = shap.TreeExplainer(model)(X)
    vals = sv.values
    if vals.ndim == 3:                                   # one column per class
        return vals[:, :, list(model.classes_).index(0)], sv
    return -vals, sv                                     # single output = class 1 log-odds


lines, chosen, importance = [], {}, {}
for set_name, cols in feature_sets.items():
    res = results[(results["Feature set"] == set_name) & results["Model"].isin(TREE_MODELS)]
    algo = res.sort_values("CV F1 mean", ascending=False)["Model"].iloc[0]
    chosen[set_name] = algo
    model = joblib.load(MODELS / f"{set_name}__{algo.replace(' ', '_')}.joblib")
    X = test.iloc[sample_idx][cols]

    t0 = time.perf_counter()
    vals, sv = phishing_shap(model, X)
    shap_time = (time.perf_counter() - t0) / len(X)

    imp = pd.Series(np.abs(vals).mean(axis=0), index=cols).sort_values(ascending=False)
    importance[set_name] = imp
    share = imp.iloc[0] / imp.sum()
    lines.append(f"{SET_LABELS[set_name]}: explained model = {algo}; SHAP {shap_time*1000:.2f} ms/record")
    lines.append(f"   top-5 features: {', '.join(imp.index[:5])}")
    lines.append(f"   top feature share of total |SHAP|: {share:.1%}")

    fig, ax = plt.subplots(figsize=(7, 5.5))
    top = imp.head(15)[::-1]
    ax.barh(top.index, top.values, color="#264653")
    ax.set_xlabel("Mean |SHAP value| (impact on phishing prediction)")
    ax.set_title(f"Global feature importance - set {SET_LABELS[set_name]}\n({algo})")
    fig.tight_layout()
    fig.savefig(FIG / f"05_shap_bar_{set_name}.png", dpi=150)
    plt.close(fig)

    plt.figure()
    shap.summary_plot(vals, X, max_display=15, show=False, plot_size=(8, 6))
    plt.title(f"SHAP beeswarm - set {SET_LABELS[set_name]} ({algo})\n"
              "right = pushes towards PHISHING", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIG / f"05_shap_beeswarm_{set_name}.png", dpi=150)
    plt.close("all")

imp_table = pd.DataFrame({SET_LABELS[k]: v.rank(ascending=False).astype(int)
                          for k, v in importance.items()})
imp_table.sort_values(SET_LABELS["A_all"]).to_csv(TAB / "05_shap_feature_ranks.csv")
for k, v in importance.items():
    v.to_csv(TAB / f"05_shap_importance_{k}.csv", header=["mean_abs_shap"])

# ---------------------------------------------------------------- LIME on set C
set_name = "C_url_only"
cols = feature_sets[set_name]
algo = chosen[set_name]
model = joblib.load(MODELS / f"{set_name}__{algo.replace(' ', '_')}.joblib")
Xc = test[cols]
pred = model.predict(Xc)
explainer = LimeTabularExplainer(
    train[cols].sample(5000, random_state=SEED).values, feature_names=cols,
    class_names=["Phishing", "Legitimate"], discretize_continuous=True, random_state=SEED)
predict_fn = lambda a: model.predict_proba(pd.DataFrame(a, columns=cols))

cases = {
    "correct_phishing": np.where((y_test.values == 0) & (pred == 0))[0][0],
    "correct_legitimate": np.where((y_test.values == 1) & (pred == 1))[0][0],
}
wrong = np.where(y_test.values != pred)[0]
if len(wrong):
    cases["misclassified"] = wrong[0]

lines.append("")
lines.append(f"LIME case studies on set C ({algo}):")
for case, i in cases.items():
    exp = explainer.explain_instance(Xc.iloc[i].values, predict_fn, num_features=10, labels=(0,))
    p_phish = predict_fn(Xc.iloc[[i]].values)[0][0]
    truth = "phishing" if y_test.iloc[i] == 0 else "legitimate"
    lines.append(f"  {case}: test row {i}, true={truth}, P(phishing)={p_phish:.3f}")
    for feat, w in exp.as_list(label=0)[:5]:
        lines.append(f"     {feat:<45} {w:+.3f}")
    fig = exp.as_pyplot_figure(label=0)
    fig.set_size_inches(8, 5)
    plt.title(f"LIME - {case.replace('_', ' ')} (true: {truth}, P(phishing)={p_phish:.2f})\n"
              "positive = pushes towards PHISHING", fontsize=10)
    plt.tight_layout()
    fig.savefig(FIG / f"05_lime_{case}.png", dpi=150)
    plt.close(fig)

# ---------------------------------------------------------------- SHAP vs LIME agreement
agree_idx = rng.choice(len(test), size=100, replace=False)
vals, _ = phishing_shap(model, Xc.iloc[agree_idx])
jaccard, lime_times = [], []
for row, i in enumerate(agree_idx):
    shap_top = set(np.argsort(-np.abs(vals[row]))[:5])
    t0 = time.perf_counter()
    exp = explainer.explain_instance(Xc.iloc[i].values, predict_fn, num_features=5, labels=(0,))
    lime_times.append(time.perf_counter() - t0)
    lime_top = {f for f, _ in exp.as_map()[0]}
    jaccard.append(len(shap_top & lime_top) / len(shap_top | lime_top))
t0 = time.perf_counter()
phishing_shap(model, Xc.iloc[agree_idx])
shap_per = (time.perf_counter() - t0) / len(agree_idx)
lines.append("")
lines.append(f"SHAP vs LIME top-5 agreement on 100 test records (set C): "
             f"mean Jaccard = {np.mean(jaccard):.2f} (median {np.median(jaccard):.2f})")
lines.append(f"Time per explanation: SHAP {shap_per*1000:.1f} ms, LIME {np.mean(lime_times)*1000:.0f} ms")

fig, ax = plt.subplots(figsize=(6, 4))
ax.hist(jaccard, bins=np.linspace(0, 1, 11), color="#2a9d8f", edgecolor="white")
ax.set_xlabel("Jaccard overlap of SHAP and LIME top-5 features")
ax.set_ylabel("Number of test records")
ax.set_title(f"SHAP-LIME agreement (set C), mean = {np.mean(jaccard):.2f}")
fig.tight_layout()
fig.savefig(FIG / "05_shap_lime_agreement.png", dpi=150)
plt.close(fig)

(TAB / "05_explained_models.json").write_text(json.dumps(chosen, indent=2))
report = "\n".join(lines)
(TAB / "05_explainability_summary.txt").write_text(report, encoding="utf-8")
print(report)
