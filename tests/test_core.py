"""
Tests for the phishing detection prototype.

Run from the project folder:  python -m pytest tests -v
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import core  # noqa: E402

SET, BEST_TREE = "C_url_only", "Random Forest"


@pytest.fixture(scope="module")
def data():
    test, meta = core.load_test_data()
    return test, meta


# ------------------------------------------------------------ data and models
def test_feature_sets_have_expected_sizes():
    assert {k: len(v) for k, v in core.FEATURE_SETS.items()} == {
        "A_all": 50, "B_no_URLSimilarityIndex": 49, "C_url_only": 21, "D_url_only_no_https": 20}


def test_test_metadata_aligned_with_features(data):
    test, meta = data
    assert len(test) == len(meta) == 47_074


@pytest.mark.parametrize("set_name", list(core.FEATURE_SETS))
@pytest.mark.parametrize("algo", core.ALGORITHMS)
def test_all_40_models_load_and_predict(set_name, algo, data):
    test, _ = data
    model = core.load_model(set_name, algo)
    X = test[core.FEATURE_SETS[set_name]].head(50)
    p = core.phishing_probability(model, X)
    assert p.shape == (50,)
    assert np.all((p >= 0) & (p <= 1))
    assert set(model.predict(X)) <= {0, 1}


def test_range_rules_hold_for_real_data(data):
    """Every real test record must pass validation (checks the range rules themselves)."""
    test, _ = data
    cols = core.FEATURE_SETS["A_all"]
    sample = test[cols].sample(500, random_state=0)
    for _, r in sample.iterrows():
        assert core.validate_features(r.to_dict(), cols) == []


# ------------------------------------------------------------ input validation
def _valid_record(data):
    test, _ = data
    return test.loc[0, core.FEATURE_SETS[SET]].to_dict()


def test_valid_input_has_no_errors(data):
    assert core.validate_features(_valid_record(data), core.FEATURE_SETS[SET]) == []


@pytest.mark.parametrize("feature,bad,message", [
    ("IsHTTPS", 2, "must be 0 or 1"),
    ("LetterRatioInURL", 1.5, "between 0 and 1"),
    ("URLLength", -3, "cannot be negative"),
    ("URLLength", "abc", "not a number"),
    ("URLLength", float("nan"), "finite"),
    ("URLLength", None, "missing"),
])
def test_invalid_inputs_are_rejected(data, feature, bad, message):
    rec = _valid_record(data)
    rec[feature] = bad
    errors = core.validate_features(rec, core.FEATURE_SETS[SET])
    assert len(errors) == 1 and message in errors[0]


def test_score_range_for_url_similarity(data):
    test, _ = data
    rec = test.loc[0, core.FEATURE_SETS["A_all"]].to_dict()
    rec["URLSimilarityIndex"] = 150
    assert "between 0 and 100" in core.validate_features(rec, core.FEATURE_SETS["A_all"])[0]


# ------------------------------------------------------------ predictions
def test_prediction_matches_known_labels(data):
    test, _ = data
    model = core.load_model(SET, BEST_TREE)
    phish = test[test.label == 0].head(20)
    legit = test[test.label == 1].head(20)
    cols = core.FEATURE_SETS[SET]
    assert (model.predict(phish[cols]) == 0).mean() >= 0.9
    assert (model.predict(legit[cols]) == 1).mean() >= 0.9


def test_predict_returns_consistent_label_and_probability(data):
    test, _ = data
    model = core.load_model(SET, BEST_TREE)
    X = test.loc[[0], core.FEATURE_SETS[SET]]
    label, p = core.predict(model, X)
    assert label in {"Phishing", "Legitimate"}
    assert (label == "Phishing") == (p >= 0.5)


def test_prediction_is_deterministic(data):
    test, _ = data
    model = core.load_model(SET, BEST_TREE)
    X = test.loc[[5], core.FEATURE_SETS[SET]]
    assert core.predict(model, X) == core.predict(model, X)


# ------------------------------------------------------------ explanations
def test_shap_values_sum_to_model_output(data):
    """SHAP 'local accuracy': base value + contributions = model output."""
    import shap
    test, _ = data
    model = core.load_model(SET, BEST_TREE)
    X = test.loc[[0], core.FEATURE_SETS[SET]]
    explainer = shap.TreeExplainer(model)
    contrib = core.shap_explanation(model, X)
    base = np.atleast_1d(explainer.expected_value)[list(model.classes_).index(0)]
    assert base + contrib.sum() == pytest.approx(core.phishing_probability(model, X)[0], abs=1e-4)


def test_shap_explanation_covers_all_features(data):
    test, _ = data
    model = core.load_model(SET, BEST_TREE)
    X = test.loc[[0], core.FEATURE_SETS[SET]]
    assert set(core.shap_explanation(model, X).index) == set(core.FEATURE_SETS[SET])


@pytest.mark.parametrize("algo", ["Random Forest", "SVM (Linear)", "K-Nearest Neighbours"])
def test_lime_explanation_works_for_any_model(algo, data):
    test, _ = data
    model = core.load_model(SET, algo)
    X = test.loc[[0], core.FEATURE_SETS[SET]]
    li = core.lime_explanation(model, X, num_features=5)
    assert len(li) == 5 and li.abs().sum() > 0


def test_lime_is_reproducible(data):
    test, _ = data
    model = core.load_model(SET, BEST_TREE)
    X = test.loc[[3], core.FEATURE_SETS[SET]]
    a = core.lime_explanation(model, X, num_features=5)
    b = core.lime_explanation(model, X, num_features=5)
    pd.testing.assert_series_equal(a, b)


# ------------------------------------------------------------ user interface
def test_streamlit_app_runs_without_errors():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=180).run()
    assert not at.exception
    assert any("Prediction" in e.value for e in at.error) or any("Prediction" in s.value for s in at.success)


def test_streamlit_manual_form_rejects_bad_input():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=180).run()
    next(n for n in at.number_input if n.label == "IsHTTPS").set_value(5)
    next(b for b in at.button if b.label == "Classify").click().run()
    errs = " ".join(e.value for e in at.error)
    assert "IsHTTPS: must be 0 or 1" in errs
