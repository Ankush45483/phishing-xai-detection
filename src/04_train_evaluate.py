"""
Step 4 - Train, tune and evaluate the ten classification algorithms.

For every feature set (A, B, C, D) and every algorithm:
  1. Hyperparameter tuning: RandomizedSearchCV (3-fold, 10 settings) on a stratified
     30,000-record subsample of the TRAINING data (keeps tuning time manageable).
  2. Cross-validation: the tuned model is scored with 5-fold stratified CV on the full
     training set. The per-fold F1 scores are used for the Friedman significance test.
  3. Final evaluation: the tuned model is refitted on all 188,296 training records and
     tested once on the held-out 47,074 test records. Training and prediction times are
     measured with n_jobs=1 so that the timing comparison is fair.

Phishing (label 0) is treated as the positive class for precision, recall and F1,
because missing a phishing site (a false negative) is the costly error.

Notes on implementation choices (discussed in the report):
  * SVM uses LinearSVC - kernel SVM scales roughly quadratically and is impractical
    on 188k records.
  * Gradient Boosting uses scikit-learn's HistGradientBoostingClassifier, a faster
    histogram-based implementation of gradient boosting.

Run from the project folder:  python src/04_train_evaluate.py   (takes ~30-60 minutes)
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
from scipy.stats import binomtest, friedmanchisquare, loguniform
from sklearn.ensemble import (AdaBoostClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             confusion_matrix, f1_score, make_scorer, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
MODELS = ROOT / "models"
for d in (FIG, TAB, MODELS):
    d.mkdir(parents=True, exist_ok=True)
SEED = 42
TUNE_SIZE = 30_000

f1_phish = make_scorer(f1_score, pos_label=0)


def scaled(estimator):
    return Pipeline([("scaler", StandardScaler()), ("model", estimator)])


# name -> (estimator, parameter search space). "model__" prefixes reach inside a Pipeline.
ALGORITHMS = {
    "Logistic Regression": (
        scaled(LogisticRegression(max_iter=3000)),
        {"model__C": loguniform(1e-3, 1e2)}),
    "Decision Tree": (
        DecisionTreeClassifier(random_state=SEED),
        {"max_depth": [None, 5, 10, 20, 30], "min_samples_leaf": [1, 2, 5, 10, 20],
         "criterion": ["gini", "entropy"]}),
    "Random Forest": (
        RandomForestClassifier(random_state=SEED, n_jobs=1),
        {"n_estimators": [100, 200, 300], "max_depth": [None, 10, 20, 30],
         "min_samples_leaf": [1, 2, 4], "max_features": ["sqrt", "log2"]}),
    "SVM (Linear)": (
        scaled(LinearSVC(dual="auto", max_iter=5000, random_state=SEED)),
        {"model__C": loguniform(1e-3, 1e1)}),
    "K-Nearest Neighbours": (
        scaled(KNeighborsClassifier(n_jobs=1)),
        {"model__n_neighbors": [3, 5, 7, 9, 11, 15], "model__weights": ["uniform", "distance"]}),
    "Naive Bayes": (
        GaussianNB(),
        {"var_smoothing": loguniform(1e-11, 1e-5)}),
    "Gradient Boosting": (
        HistGradientBoostingClassifier(random_state=SEED),
        {"learning_rate": [0.03, 0.05, 0.1, 0.2], "max_iter": [100, 200, 300],
         "max_leaf_nodes": [15, 31, 63], "l2_regularization": [0.0, 0.1, 1.0]}),
    "AdaBoost": (
        AdaBoostClassifier(random_state=SEED),
        {"n_estimators": [50, 100, 200, 300], "learning_rate": [0.1, 0.5, 1.0]}),
    "Extra Trees": (
        ExtraTreesClassifier(random_state=SEED, n_jobs=1),
        {"n_estimators": [100, 200, 300], "max_depth": [None, 10, 20, 30],
         "min_samples_leaf": [1, 2, 4], "max_features": ["sqrt", "log2"]}),
    "Multi-Layer Perceptron": (
        scaled(MLPClassifier(early_stopping=True, max_iter=200, random_state=SEED)),
        {"model__hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64)],
         "model__alpha": loguniform(1e-5, 1e-2), "model__learning_rate_init": [1e-3, 3e-3]}),
}


def scores_for_auc(model, X):
    """Score where a HIGHER value means MORE likely phishing (label 0)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, list(model.classes_).index(0)]
    return -model.decision_function(X)  # LinearSVC: positive decision = label 1


def mcnemar(y_true, pred_a, pred_b):
    """Exact McNemar test: do two models make significantly different errors?"""
    a_right, b_right = pred_a == y_true, pred_b == y_true
    n01, n10 = int((a_right & ~b_right).sum()), int((~a_right & b_right).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, p


train = pd.read_csv(PROC / "train.csv")
test = pd.read_csv(PROC / "test.csv")
feature_sets = json.loads((PROC / "feature_sets.json").read_text())
y_train, y_test = train.pop("label"), test.pop("label")
tune_idx, _ = train_test_split(train.index, train_size=TUNE_SIZE, stratify=y_train,
                               random_state=SEED)

cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
test_rows, cv_rows, best_params, stats_lines = [], [], {}, []
predictions = {}

for set_name, cols in feature_sets.items():
    Xtr, Xte = train[cols], test[cols]
    predictions[set_name] = {}
    best_params[set_name] = {}
    for algo, (estimator, space) in ALGORITHMS.items():
        t_start = time.perf_counter()
        search = RandomizedSearchCV(estimator, space, n_iter=10, scoring=f1_phish, cv=cv3,
                                    n_jobs=-1, random_state=SEED, error_score="raise")
        search.fit(Xtr.loc[tune_idx], y_train.loc[tune_idx])
        model = search.best_estimator_
        best_params[set_name][algo] = {k: (v if isinstance(v, (int, float, str, type(None)))
                                           else str(v)) for k, v in search.best_params_.items()}

        fold_f1 = cross_val_score(model, Xtr, y_train, cv=cv5, scoring=f1_phish, n_jobs=5)
        cv_rows += [{"Feature set": set_name, "Model": algo, "Fold": i + 1, "F1": s}
                    for i, s in enumerate(fold_f1)]

        t0 = time.perf_counter()
        model.fit(Xtr, y_train)
        train_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = model.predict(Xte)
        pred_time = time.perf_counter() - t0
        tn_like = confusion_matrix(y_test, pred, labels=[0, 1])  # rows: true phish, true legit
        predictions[set_name][algo] = pred

        test_rows.append({
            "Feature set": set_name, "Model": algo,
            "CV F1 mean": fold_f1.mean(), "CV F1 std": fold_f1.std(),
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, pos_label=0),
            "Recall": recall_score(y_test, pred, pos_label=0),
            "F1": f1_score(y_test, pred, pos_label=0),
            "ROC-AUC": roc_auc_score((y_test == 0).astype(int), scores_for_auc(model, Xte)),
            "Missed phishing (FN)": int(tn_like[0, 1]),
            "False alarms (FP)": int(tn_like[1, 0]),
            "Train time (s)": train_time, "Predict time (s)": pred_time,
        })
        joblib.dump(model, MODELS / f"{set_name}__{algo.replace(' ', '_')}.joblib", compress=3)
        print(f"[{set_name}] {algo:<24} CV F1={fold_f1.mean():.4f}  test F1={test_rows[-1]['F1']:.4f}"
              f"  train={train_time:.1f}s  ({time.perf_counter() - t_start:.0f}s total)", flush=True)

    # ---- Significance tests for this feature set
    cv_df = pd.DataFrame([r for r in cv_rows if r["Feature set"] == set_name])
    wide = cv_df.pivot(index="Fold", columns="Model", values="F1")
    stat, p = friedmanchisquare(*[wide[c] for c in wide.columns])
    ranks = wide.rank(axis=1, ascending=False).mean().sort_values()
    stats_lines.append(f"== {set_name} ==")
    stats_lines.append(f"Friedman test on 5-fold CV F1 of 10 models: chi2={stat:.2f}, p={p:.2e}")
    stats_lines.append("Average rank (1 = best): " +
                       ", ".join(f"{m} {r:.1f}" for m, r in ranks.items()))
    res_set = pd.DataFrame([r for r in test_rows if r["Feature set"] == set_name])
    top2 = res_set.sort_values("CV F1 mean", ascending=False)["Model"].iloc[:2].tolist()
    n01, n10, pm = mcnemar(y_test.values, predictions[set_name][top2[0]],
                           predictions[set_name][top2[1]])
    stats_lines.append(f"McNemar (test set) {top2[0]} vs {top2[1]}: only-first-correct={n01}, "
                       f"only-second-correct={n10}, p={pm:.3g}")
    stats_lines.append("")

results = pd.DataFrame(test_rows)
results.to_csv(TAB / "04_test_results.csv", index=False)
pd.DataFrame(cv_rows).to_csv(TAB / "04_cv_fold_scores.csv", index=False)
(TAB / "04_best_params.json").write_text(json.dumps(best_params, indent=2))
(TAB / "04_statistical_tests.txt").write_text("\n".join(stats_lines), encoding="utf-8")
print("\n".join(stats_lines))

# ---------------------------------------------------------------- Figures
set_labels = {"A_all": "A: All", "B_no_URLSimilarityIndex": "B: No URLSimIdx",
              "C_url_only": "C: URL-only", "D_url_only_no_https": "D: URL-only, no HTTPS"}
order = list(ALGORITHMS)

pivot_f1 = results.pivot(index="Model", columns="Feature set", values="F1").loc[order]
pivot_f1 = pivot_f1[list(feature_sets)].rename(columns=set_labels)
pivot_f1.round(4).to_csv(TAB / "04_f1_matrix.csv")
fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(pivot_f1.values, cmap="viridis", aspect="auto")
ax.set_xticks(range(pivot_f1.shape[1]), pivot_f1.columns, rotation=20, ha="right")
ax.set_yticks(range(len(order)), order)
for i in range(pivot_f1.shape[0]):
    for j in range(pivot_f1.shape[1]):
        v = pivot_f1.values[i, j]
        ax.text(j, i, f"{v:.4f}", ha="center", va="center",
                color="white" if v < pivot_f1.values.mean() else "black", fontsize=8)
fig.colorbar(im, ax=ax, label="Test F1 (phishing)")
ax.set_title("Test F1-score of each algorithm on each feature set")
fig.tight_layout()
fig.savefig(FIG / "04_f1_heatmap.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 5))
err = results.assign(Errors=results["Missed phishing (FN)"] + results["False alarms (FP)"])
err.pivot(index="Model", columns="Feature set", values="Errors").loc[order][list(feature_sets)] \
    .rename(columns=set_labels).plot.bar(ax=ax, logy=True, width=0.8)
ax.set_ylabel("Misclassified test records (log scale)")
ax.set_title("Number of errors on the 47,074 test records")
ax.set_xlabel("")
plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
fig.tight_layout()
fig.savefig(FIG / "04_errors_by_model.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))
t = results[results["Feature set"] == "A_all"].set_index("Model").loc[order]
ax.barh(order[::-1], t["Train time (s)"][::-1], color="#457b9d", label="Training")
ax.barh(order[::-1], t["Predict time (s)"][::-1], left=t["Train time (s)"][::-1],
        color="#e76f51", label="Prediction")
ax.set_xscale("log")
ax.set_xlabel("Seconds (log scale, single CPU core)")
ax.set_title("Computational cost on feature set A (188k training records)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "04_time_by_model.png", dpi=150)
plt.close(fig)

# ROC curves and confusion matrices on the most realistic set (C, URL-only)
real = "C_url_only"
fig, ax = plt.subplots(figsize=(6.5, 6))
for algo in order:
    model = joblib.load(MODELS / f"{real}__{algo.replace(' ', '_')}.joblib")
    RocCurveDisplay.from_predictions((y_test == 0).astype(int), scores_for_auc(model, test[feature_sets[real]]),
                                     name=algo, ax=ax)
ax.set_xlim(0, 0.2)
ax.set_ylim(0.8, 1.0)
ax.set_title("ROC curves, feature set C (zoomed)")
ax.legend(fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "04_roc_url_only.png", dpi=150)
plt.close(fig)

fig, axes = plt.subplots(2, 5, figsize=(17, 7))
for ax, algo in zip(axes.ravel(), order):
    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions[real][algo], labels=[0, 1], display_labels=["Phish", "Legit"],
        ax=ax, colorbar=False, values_format="d")
    ax.set_title(algo, fontsize=10)
fig.suptitle("Confusion matrices, feature set C (URL-only)")
fig.tight_layout()
fig.savefig(FIG / "04_confusion_url_only.png", dpi=150)
plt.close(fig)

print(results.round(4).to_string(index=False))
