"""
Explainable Phishing Website Detector - Streamlit prototype.

Run from the project folder:  streamlit run app/app.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import core

st.set_page_config(page_title="Explainable Phishing Detector", page_icon="🛡️", layout="wide")


@st.cache_data
def load_results():
    return pd.read_csv(core.ROOT / "outputs" / "tables" / "04_test_results.csv")


def contribution_chart(series: pd.Series, title: str):
    s = series.head(10)[::-1]
    fig, ax = plt.subplots(figsize=(6, 0.42 * len(s) + 1))
    ax.barh(s.index, s.values, color=np.where(s.values > 0, "#d62828", "#2a9d8f"))
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("← towards legitimate      towards phishing →")
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    return fig


def plain_english(series: pd.Series) -> str:
    to_phish = [f for f, v in series.head(10).items() if v > 0][:3]
    to_legit = [f for f, v in series.head(10).items() if v < 0][:3]
    parts = []
    if to_phish:
        parts.append("**pointing to phishing:** " + ", ".join(f"`{f}`" for f in to_phish))
    if to_legit:
        parts.append("**pointing to legitimate:** " + ", ".join(f"`{f}`" for f in to_legit))
    return "Most influential features " + "; ".join(parts) + "."


def show_result(model, algo, X):
    label, p = core.predict(model, X)
    c1, c2 = st.columns([1, 1])
    with c1:
        if label == "Phishing":
            st.error(f"### ⚠️ Prediction: PHISHING")
        else:
            st.success(f"### ✅ Prediction: LEGITIMATE")
    with c2:
        st.metric("Phishing probability", f"{p:.1%}")
        st.progress(min(max(p, 0.0), 1.0))

    st.subheader("Why did the model decide this?")
    left, right = st.columns(2)
    with left:
        if algo in core.TREE_MODELS:
            sh = core.shap_explanation(model, X)
            st.pyplot(contribution_chart(sh, "SHAP: feature contributions"))
            st.markdown(plain_english(sh))
        else:
            st.info("SHAP explanations are shown for tree-based models (Decision Tree, "
                    "Random Forest, Extra Trees, Gradient Boosting). Select one of these "
                    "in the sidebar to see SHAP, or use the LIME explanation.")
    with right:
        with st.spinner("Computing LIME explanation..."):
            li = core.lime_explanation(model, X)
        st.pyplot(contribution_chart(li, "LIME: local feature weights"))
        st.markdown(plain_english(li))


# ----------------------------------------------------------------- Sidebar
results = load_results()
st.sidebar.title("Settings")
set_name = st.sidebar.selectbox("Feature set", list(core.FEATURE_SETS),
                                index=list(core.FEATURE_SETS).index("C_url_only"),
                                format_func=core.SET_LABELS.get)
res_set = results[results["Feature set"] == set_name].sort_values("CV F1 mean", ascending=False)
best = res_set[res_set["Model"].isin(core.TREE_MODELS)]["Model"].iloc[0]
algo = st.sidebar.selectbox("Model", core.ALGORITHMS, index=core.ALGORITHMS.index(best),
                            help="The default is the tree-based model with the best "
                                 "cross-validated F1, so that both SHAP and LIME can be shown.")
row = res_set[res_set["Model"] == algo].iloc[0]
st.sidebar.markdown("**Test-set performance of this model**")
st.sidebar.table(pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "Missed phishing"],
    "Value": [f"{row['Accuracy']:.4f}", f"{row['Precision']:.4f}", f"{row['Recall']:.4f}",
              f"{row['F1']:.4f}", f"{row['ROC-AUC']:.4f}", f"{int(row['Missed phishing (FN)'])}"],
}).set_index("Metric"))
st.sidebar.caption("Research prototype for an MSc project. It does not guarantee protection "
                   "against phishing.")

cols = core.FEATURE_SETS[set_name]
model = core.load_model(set_name, algo)
test, meta = core.load_test_data()

# ----------------------------------------------------------------- Main page
st.title("🛡️ Explainable Phishing Website Detector")
st.write("Classifies a website as **phishing** or **legitimate** using a machine learning model "
         "trained on the PhiUSIIL dataset, and explains the decision with **SHAP** and **LIME**.")

if "row" not in st.session_state:
    st.session_state.row = 0

tab_test, tab_manual = st.tabs(["🔎 Check a website from the test set", "✏️ Enter features manually"])

with tab_test:
    c1, c2 = st.columns([3, 1])
    with c2:
        if st.button("🎲 Random website", use_container_width=True):
            st.session_state.row = int(np.random.randint(len(test)))
    with c1:
        st.session_state.row = st.number_input(
            "Test record number", min_value=0, max_value=len(test) - 1,
            value=st.session_state.row, step=1)
    i = st.session_state.row
    truth = "Phishing" if test.loc[i, "label"] == 0 else "Legitimate"
    st.markdown(f"**URL:** `{meta.loc[i, 'URL']}`  \n**True label:** {truth}")
    X = test.loc[[i], cols]
    with st.expander("Show the feature values used by the model"):
        st.dataframe(X.T.rename(columns={i: "value"}), use_container_width=True)
    show_result(model, algo, X)

with tab_manual:
    st.write("Enter the website's feature values (pre-filled with the selected test record). "
             "Binary features take 0 or 1; ratios are between 0 and 1.")
    defaults = test.loc[st.session_state.row, cols]
    with st.form("manual"):
        grid = st.columns(3)
        values = {}
        for k, c in enumerate(cols):
            values[c] = grid[k % 3].number_input(c, value=float(defaults[c]), format="%.6g")
        submitted = st.form_submit_button("Classify")
    if submitted:
        errors = core.validate_features(values, cols)
        if errors:
            st.error("Please correct the following:\n\n" + "\n".join(f"- {e}" for e in errors))
        else:
            show_result(model, algo, core.to_frame(values, cols))
