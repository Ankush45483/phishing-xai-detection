"""
Core logic of the phishing detection prototype, kept separate from the Streamlit
user interface so that it can be unit-tested (see tests/test_core.py).
"""
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
SEED = 42

FEATURE_SETS = json.loads((PROC / "feature_sets.json").read_text())
SET_LABELS = {
    "A_all": "A - All 50 features",
    "B_no_URLSimilarityIndex": "B - All except URLSimilarityIndex",
    "C_url_only": "C - URL-only features",
    "D_url_only_no_https": "D - URL-only, without IsHTTPS",
}
ALGORITHMS = ["Logistic Regression", "Decision Tree", "Random Forest", "SVM (Linear)",
              "K-Nearest Neighbours", "Naive Bayes", "Gradient Boosting", "AdaBoost",
              "Extra Trees", "Multi-Layer Perceptron"]
TREE_MODELS = {"Decision Tree", "Random Forest", "Extra Trees", "Gradient Boosting"}

# Valid value ranges, used to validate manually entered features
BINARY = {"IsDomainIP", "HasObfuscation", "IsHTTPS", "HasTitle", "HasFavicon", "Robots",
          "IsResponsive", "HasDescription", "HasExternalFormSubmit", "HasSocialNet",
          "HasSubmitButton", "HasHiddenFields", "HasPasswordField", "Bank", "Pay", "Crypto",
          "HasCopyrightInfo"}
RATIO_0_1 = {"CharContinuationRate", "TLDLegitimateProb", "URLCharProb", "ObfuscationRatio",
             "LetterRatioInURL", "DegitRatioInURL", "SpacialCharRatioInURL"}
SCORE_0_100 = {"URLSimilarityIndex", "DomainTitleMatchScore", "URLTitleMatchScore"}
# Every other feature is a non-negative count or length.


def model_path(set_name, algo):
    return MODELS / f"{set_name}__{algo.replace(' ', '_')}.joblib"


@lru_cache(maxsize=None)
def load_model(set_name, algo):
    return joblib.load(model_path(set_name, algo))


@lru_cache(maxsize=1)
def load_test_data():
    test = pd.read_csv(PROC / "test.csv")
    meta = pd.read_csv(PROC / "test_meta.csv")
    return test, meta


@lru_cache(maxsize=1)
def load_train_sample(n=5000):
    return pd.read_csv(PROC / "train.csv").sample(n, random_state=SEED)


def validate_features(values: dict, cols) -> list:
    """Return a list of human-readable problems; an empty list means the input is valid."""
    errors = []
    for c in cols:
        if c not in values or values[c] is None:
            errors.append(f"{c}: value is missing")
            continue
        try:
            v = float(values[c])
        except (TypeError, ValueError):
            errors.append(f"{c}: '{values[c]}' is not a number")
            continue
        if not np.isfinite(v):
            errors.append(f"{c}: value must be a finite number")
        elif c in BINARY and v not in (0, 1):
            errors.append(f"{c}: must be 0 or 1")
        elif c in RATIO_0_1 and not 0 <= v <= 1:
            errors.append(f"{c}: must be between 0 and 1")
        elif c in SCORE_0_100 and not 0 <= v <= 100:
            errors.append(f"{c}: must be between 0 and 100")
        elif v < 0:
            errors.append(f"{c}: cannot be negative")
    return errors


def to_frame(values: dict, cols) -> pd.DataFrame:
    return pd.DataFrame([[float(values[c]) for c in cols]], columns=cols)


def phishing_probability(model, X: pd.DataFrame) -> np.ndarray:
    """Probability-like score of the PHISHING class (label 0), in [0, 1]."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, list(model.classes_).index(0)]
    d = model.decision_function(X)          # LinearSVC: no probabilities
    return 1 / (1 + np.exp(d))              # logistic squash; positive d = legitimate


def predict(model, X: pd.DataFrame):
    """Return (label text, phishing probability) for a single record."""
    p = float(phishing_probability(model, X)[0])
    label = "Phishing" if model.predict(X)[0] == 0 else "Legitimate"
    return label, p


def shap_explanation(model, X: pd.DataFrame) -> pd.Series:
    """Per-feature SHAP contribution towards PHISHING for one record (tree models only)."""
    sv = shap.TreeExplainer(model)(X)
    vals = sv.values
    if vals.ndim == 3:
        vals = vals[:, :, list(model.classes_).index(0)]
    else:
        vals = -vals
    return pd.Series(vals[0], index=X.columns).sort_values(key=np.abs, ascending=False)


def lime_explanation(model, X: pd.DataFrame, num_features=10) -> pd.Series:
    """LIME weights towards PHISHING for one record (works with any model)."""
    cols = list(X.columns)
    background = load_train_sample()[cols].values
    explainer = LimeTabularExplainer(background, feature_names=cols,
                                     class_names=["Phishing", "Legitimate"],
                                     discretize_continuous=True, random_state=SEED)

    def fn(a):
        p = phishing_probability(model, pd.DataFrame(a, columns=cols))
        return np.column_stack([p, 1 - p])

    exp = explainer.explain_instance(X.iloc[0].values, fn, num_features=num_features, labels=(0,))
    return pd.Series(dict(exp.as_list(label=0)))
