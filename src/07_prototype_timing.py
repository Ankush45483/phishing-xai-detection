"""
Step 7 - Performance test of the prototype's core functions.

Measures, for 100 random test records, how long the prototype takes to
(1) predict, (2) compute a SHAP explanation and (3) compute a LIME explanation,
for the default model (Gradient Boosting) and the best model (MLP) on feature set C.

Run from the project folder:  python src/07_prototype_timing.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import core  # noqa: E402

SET = "C_url_only"
test, _ = core.load_test_data()
cols = core.FEATURE_SETS[SET]
rows = test.sample(100, random_state=7).index
core.load_train_sample()  # warm the cache so file loading is not timed

results = []
for algo in ["Gradient Boosting", "Multi-Layer Perceptron"]:
    model = core.load_model(SET, algo)
    times = {"predict": [], "shap": [], "lime": []}
    for i in rows:
        X = test.loc[[i], cols]
        t0 = time.perf_counter(); core.predict(model, X); times["predict"].append(time.perf_counter() - t0)
        if algo in core.TREE_MODELS:
            t0 = time.perf_counter(); core.shap_explanation(model, X); times["shap"].append(time.perf_counter() - t0)
        t0 = time.perf_counter(); core.lime_explanation(model, X); times["lime"].append(time.perf_counter() - t0)
    for step, vals in times.items():
        if vals:
            v = np.array(vals) * 1000
            results.append({"Model": algo, "Step": step, "Mean (ms)": v.mean(),
                            "Median (ms)": np.median(v), "95th percentile (ms)": np.percentile(v, 95),
                            "Max (ms)": v.max()})

df = pd.DataFrame(results).round(1)
df.to_csv(ROOT / "outputs" / "tables" / "07_prototype_timing.csv", index=False)
print(df.to_string(index=False))
