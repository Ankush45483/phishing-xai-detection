"""
Step 1 - Exploratory Data Analysis (EDA) of the PhiUSIIL Phishing URL Dataset.

What this script does:
  1. Loads the dataset and reports its size and column types.
  2. Checks data quality: missing values, duplicate rows, duplicate URLs.
  3. Checks the class balance (legitimate = 1, phishing = 0).
  4. Summarises the numeric features and compares them between the two classes.
  5. Saves charts to outputs/figures and tables to outputs/tables.

Run from the project folder:  python src/01_data_exploration.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv"
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")
CLASS_NAMES = {0: "Phishing", 1: "Legitimate"}

df = pd.read_csv(DATA, encoding_errors="replace")
lines = []
log = lines.append

# ---------------------------------------------------------------- 1. Overview
log(f"Rows: {df.shape[0]:,}   Columns: {df.shape[1]}")
text_cols = df.select_dtypes("object").columns.tolist()
num_cols = [c for c in df.select_dtypes("number").columns if c != "label"]
log(f"Text (identifier) columns: {text_cols}")
log(f"Numeric feature columns: {len(num_cols)}")

# ---------------------------------------------------------------- 2. Quality
log(f"Missing values (total): {int(df.isna().sum().sum())}")
log(f"Fully duplicated rows: {int(df.duplicated().sum())}")
dup_urls = df[df["URL"].duplicated(keep=False)]
log(f"Rows sharing a URL with another row: {len(dup_urls):,} "
    f"({df['URL'].duplicated().sum():,} extra copies)")
conflict = dup_urls.groupby("URL")["label"].nunique()
log(f"Duplicated URLs with conflicting labels: {int((conflict > 1).sum())}")
constant = [c for c in num_cols if df[c].nunique() <= 1]
log(f"Constant (zero-variance) features: {constant or 'none'}")

# ---------------------------------------------------------------- 3. Classes
counts = df["label"].value_counts().rename(index=CLASS_NAMES)
for name, n in counts.items():
    log(f"{name}: {n:,} ({n / len(df):.1%})")

fig, ax = plt.subplots(figsize=(5, 4))
counts.plot.bar(ax=ax, color=["#2a9d8f", "#e76f51"], rot=0)
ax.set_title("Class distribution in PhiUSIIL")
ax.set_ylabel("Number of websites")
for i, v in enumerate(counts.values):
    ax.text(i, v, f"{v:,}", ha="center", va="bottom")
fig.tight_layout()
fig.savefig(FIG / "01_class_distribution.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- 4. Features
desc = df[num_cols].describe().T
desc.to_csv(TAB / "01_feature_summary.csv")

by_class = df.groupby("label")[num_cols].mean().T.rename(columns=CLASS_NAMES)
by_class["Difference"] = by_class["Legitimate"] - by_class["Phishing"]
by_class.to_csv(TAB / "01_feature_means_by_class.csv")

# Features most correlated with the label
corr_label = df[num_cols + ["label"]].corr()["label"].drop("label")
corr_label = corr_label.reindex(corr_label.abs().sort_values(ascending=False).index)
corr_label.to_csv(TAB / "01_correlation_with_label.csv", header=["correlation"])
log("Top 10 features by |correlation| with label:")
for f, v in corr_label.head(10).items():
    log(f"   {f:<28} {v:+.3f}")

fig, ax = plt.subplots(figsize=(7, 8))
top = corr_label.head(20)[::-1]
ax.barh(top.index, top.values, color=np.where(top.values > 0, "#2a9d8f", "#e76f51"))
ax.set_title("Top 20 features by correlation with label\n(positive = more typical of legitimate)")
ax.set_xlabel("Pearson correlation with label")
fig.tight_layout()
fig.savefig(FIG / "01_correlation_with_label.png", dpi=150)
plt.close(fig)

# Highly inter-correlated feature pairs (redundancy)
corr = df[num_cols].corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
pairs = upper.stack().sort_values(ascending=False)
pairs = pairs[pairs > 0.9]
pairs.to_csv(TAB / "01_highly_correlated_pairs.csv", header=["abs_correlation"])
log(f"Feature pairs with |correlation| > 0.9: {len(pairs)}")
for (a, b), v in pairs.items():
    log(f"   {a} ~ {b}: {v:.3f}")

fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(df[num_cols].corr(), cmap="coolwarm", center=0, ax=ax,
            xticklabels=True, yticklabels=True, cbar_kws={"shrink": 0.6})
ax.set_title("Correlation matrix of numeric features")
ax.tick_params(labelsize=7)
fig.tight_layout()
fig.savefig(FIG / "01_correlation_heatmap.png", dpi=150)
plt.close(fig)

# Distributions of the 6 most label-correlated features, split by class
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, f in zip(axes.ravel(), corr_label.head(6).index):
    for lab, colour in [(0, "#e76f51"), (1, "#2a9d8f")]:
        vals = df.loc[df["label"] == lab, f]
        vals = vals.clip(upper=vals.quantile(0.99))
        ax.hist(vals, bins=40, alpha=0.6, color=colour, label=CLASS_NAMES[lab], density=True)
    ax.set_title(f)
    ax.legend(fontsize=8)
fig.suptitle("Distribution of the six most label-correlated features (by class)")
fig.tight_layout()
fig.savefig(FIG / "01_top_feature_distributions.png", dpi=150)
plt.close(fig)

report = "\n".join(lines)
(TAB / "01_eda_summary.txt").write_text(report, encoding="utf-8")
print(report)
