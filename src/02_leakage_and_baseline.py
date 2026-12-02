"""
Step 2 - Data leakage check and quick baseline experiments.

Why: early EDA showed that every legitimate record has URLSimilarityIndex = 100
and a URL that starts with "https://www.". If a single feature (or a simple
pattern) separates the classes, models will score ~100% without learning
anything useful about phishing. This script measures that risk.

What this script does:
  1. Removes duplicate URLs (so the same site cannot be in train and test).
  2. Single-feature test: how accurate is a one-split decision tree (a "stump")
     that only sees ONE feature? High accuracy = that feature alone gives the answer.
  3. Simple-rule test: accuracy of "URLSimilarityIndex == 100 -> legitimate"
     and "URL starts with https://www. -> legitimate".
  4. Baseline experiments with Logistic Regression and Random Forest on three
     feature sets (the plan for the main experiments):
        A = all 50 numeric features
        B = all features except URLSimilarityIndex
        C = URL-only features (could be computed from a live URL, no page download)

Run from the project folder:  python src/02_leakage_and_baseline.py
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv"
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
SEED = 42

ID_COLS = ["FILENAME", "URL", "Domain", "TLD", "Title"]
URL_ONLY = [
    "URLLength", "DomainLength", "IsDomainIP", "CharContinuationRate",
    "TLDLegitimateProb", "URLCharProb", "TLDLength", "NoOfSubDomain",
    "HasObfuscation", "NoOfObfuscatedChar", "ObfuscationRatio",
    "NoOfLettersInURL", "LetterRatioInURL", "NoOfDegitsInURL", "DegitRatioInURL",
    "NoOfEqualsInURL", "NoOfQMarkInURL", "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL", "SpacialCharRatioInURL", "IsHTTPS",
]

lines = []
log = lines.append

df = pd.read_csv(DATA, encoding_errors="replace")
before = len(df)
df = df.drop_duplicates(subset="URL").reset_index(drop=True)
log(f"Removed {before - len(df):,} duplicate-URL rows -> {len(df):,} rows remain")

y = df["label"]
features = [c for c in df.columns if c not in ID_COLS + ["label"]]

# ------------------------------------------------- 1. Single-feature stumps
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
stump = DecisionTreeClassifier(max_depth=1, random_state=SEED)
single = pd.Series(
    {f: cross_val_score(stump, df[[f]], y, cv=cv, scoring="accuracy").mean() for f in features}
).sort_values(ascending=False)
single.to_csv(TAB / "02_single_feature_accuracy.csv", header=["cv_accuracy"])
log("Single-feature (one split) 5-fold CV accuracy, top 10:")
for f, v in single.head(10).items():
    log(f"   {f:<28} {v:.4f}")

fig, ax = plt.subplots(figsize=(7, 6))
top = single.head(15)[::-1]
ax.barh(top.index, top.values, color="#457b9d")
ax.axvline(y.mean(), color="grey", ls="--", label=f"Always guess 'legitimate' ({y.mean():.3f})")
ax.set_xlim(0.5, 1.0)
ax.set_xlabel("Accuracy using ONLY this feature (one decision split)")
ax.set_title("How much can a single feature predict the label?")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "02_single_feature_accuracy.png", dpi=150)
plt.close(fig)

# ------------------------------------------------- 2. Simple rules
rule1 = (df["URLSimilarityIndex"] == 100).astype(int)
rule2 = df["URL"].str.startswith("https://www.").astype(int)
log(f"Rule 'URLSimilarityIndex == 100 -> legitimate' accuracy: {accuracy_score(y, rule1):.4f}")
log(f"Rule 'URL starts with https://www. -> legitimate' accuracy: {accuracy_score(y, rule2):.4f}")
log(f"Legitimate rows with URLSimilarityIndex == 100: {(df.loc[y == 1, 'URLSimilarityIndex'] == 100).mean():.1%}")
log(f"Phishing rows with URLSimilarityIndex == 100: {(df.loc[y == 0, 'URLSimilarityIndex'] == 100).mean():.1%}")
log(f"Legitimate URLs starting with https://www.: {rule2[y == 1].mean():.1%}")
log(f"Phishing URLs starting with https://www.: {rule2[y == 0].mean():.1%}")

# ------------------------------------------------- 3. Baseline experiments
feature_sets = {
    "A: All features": features,
    "B: Without URLSimilarityIndex": [f for f in features if f != "URLSimilarityIndex"],
    "C: URL-only features": URL_ONLY,
}
models = {
    "Logistic Regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED),
}

X_train_all, X_test_all, y_train, y_test = train_test_split(
    df[features], y, test_size=0.2, stratify=y, random_state=SEED)

rows = []
for set_name, cols in feature_sets.items():
    for model_name, make in models.items():
        model = make()
        t0 = time.perf_counter()
        model.fit(X_train_all[cols], y_train)
        train_time = time.perf_counter() - t0
        pred = model.predict(X_test_all[cols])
        prob = model.predict_proba(X_test_all[cols])[:, 1]
        rows.append({
            "Feature set": set_name, "Model": model_name, "No. features": len(cols),
            "Accuracy": accuracy_score(y_test, pred),
            "Precision (phishing)": precision_score(y_test, pred, pos_label=0),
            "Recall (phishing)": recall_score(y_test, pred, pos_label=0),
            "F1 (phishing)": f1_score(y_test, pred, pos_label=0),
            "ROC-AUC": roc_auc_score(y_test, prob),
            "Train time (s)": train_time,
        })
res = pd.DataFrame(rows)
res.to_csv(TAB / "02_baseline_results.csv", index=False)
log("Baseline results on the 20% test set:")
log(res.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 4.5))
pivot = res.pivot(index="Feature set", columns="Model", values="F1 (phishing)")
pivot.plot.bar(ax=ax, rot=0, color=["#e9c46a", "#264653"])
ax.set_ylim(max(0.0, pivot.values.min() - 0.05), 1.0)
ax.set_ylabel("F1-score (phishing class)")
ax.set_title("Baseline F1 by feature set")
ax.set_xlabel("")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
for c in ax.containers:
    ax.bar_label(c, fmt="%.3f", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "02_baseline_f1_by_feature_set.png", dpi=150)
plt.close(fig)

report = "\n".join(lines)
(TAB / "02_leakage_summary.txt").write_text(report, encoding="utf-8")
print(report)
