# Explainable ML for Phishing Website Detection – Technical Work

MSc project: *Design and Evaluation of an Explainable Machine Learning System for Phishing Website Detection*.
Every number below comes from the scripts in `src/` and can be regenerated.

---

## 1. How to run everything

The dataset and the trained models are **not stored in this repository** because they are large.
The first command downloads the dataset from UCI, and the scripts recreate the models.

```
pip install -r requirements.txt
python src/00_download_data.py         # download PhiUSIIL from UCI  (~1 min)
python src/01_data_exploration.py      # EDA                         (~1 min)
python src/02_leakage_and_baseline.py  # leakage check + baselines   (~2 min)
python src/03_preprocessing.py         # cleaning + train/test split (~30 s)
python src/04_train_evaluate.py        # 10 algorithms x 4 sets      (~45 min)
python src/05_explainability.py        # SHAP + LIME                 (~1 min)
python -m pytest tests -v              # 62 automated tests          (~15 s)
```
Start the prototype: **double-click `run_app.bat`**, or run `streamlit run app/app.py`. It opens in your browser at http://localhost:8501.

## 2. Project structure

| Path | Contents |
|---|---|
| `data/` | Created by `00_download_data.py` and `03_preprocessing.py` (not in the repository) |
| `src/00–05_*.py` | The analysis pipeline, one script per stage |
| `src/07_prototype_timing.py` | Response-time test of the prototype |
| `models/` | The 40 trained models, created by `04_train_evaluate.py` (not in the repository) |
| `app/core.py` | Prototype logic: validation, prediction, SHAP, LIME |
| `app/app.py` | Streamlit user interface |
| `tests/test_core.py` | Automated tests of the prototype |
| `outputs/figures/` | All charts for the dissertation |
| `outputs/tables/` | All result tables (CSV) and text summaries |

---

## 3. Method in brief (for the Research Design / Implementation chapters)

- **Data:** PhiUSIIL (Prasad and Chandra, 2024), 235,795 records. 425 duplicate URLs were removed, leaving 235,370. The 5 identifier columns were dropped and 50 numeric features kept.
- **Split:** a stratified 80:20 split gives 188,296 training and 47,074 test records, with 42.7% phishing in both.
- **Feature sets:**

| Set | Features | Purpose |
|---|---|---|
| A | all 50 | standard approach used in most studies |
| B | 49 (no URLSimilarityIndex) | removes the single leaking feature |
| C | 21 URL-only | what a real-time tool could compute without loading the page |
| D | 20 URL-only, no IsHTTPS | also removes the HTTPS artefact (every legitimate site is HTTPS) |

- **Algorithms (10):** Logistic Regression, Decision Tree, Random Forest, SVM (LinearSVC), KNN, Gaussian Naive Bayes, Gradient Boosting (HistGradientBoosting), AdaBoost, Extra Trees, MLP.
  - LinearSVC is used because kernel SVM is impractical on 188k records.
  - HistGradientBoosting is scikit-learn's fast implementation of gradient boosting.
- **Tuning:** RandomizedSearchCV with 10 settings and 3-fold CV on a stratified 30k training subsample, scored on phishing F1. Best settings are in `outputs/tables/04_best_params.json`.
- **Evaluation:**
  - 5-fold stratified CV on the full training set.
  - A single final test on the held-out set.
  - Metrics: accuracy, precision, recall and F1 with **phishing as the positive class**, plus ROC-AUC, missed phishing (FN), false alarms (FP), and training and prediction time on one CPU core.
- **Statistics:** a Friedman test across the 10 models on CV F1 scores, and McNemar's test between the top two models on the test set.
- **Explainability:**
  - SHAP TreeExplainer on the best tree model for each set (Gradient Boosting in all four sets).
  - LIME case studies.
  - SHAP–LIME agreement measured with the Jaccard overlap of their top-5 features on 100 test records.
- **Prototype:** a Streamlit app with model selection, test-record lookup, manual feature entry with validation, the prediction and probability, and SHAP plus LIME explanations.

---

## 4. Results (for the Results chapter)

### 4.1 Leakage analysis (`02_*`)
- `URLSimilarityIndex = 100 → legitimate` is **99.67%** accurate on its own. 100% of legitimate sites have the value 100, against 0.8% of phishing sites.
- **100%** of legitimate URLs start with `https://www.`, against 2.4% of phishing URLs. **100%** of legitimate sites use HTTPS, against 49% of phishing sites.

### 4.2 Test-set F1 (phishing), from `outputs/tables/04_f1_matrix.csv`

| Model | A: All | B: no URLSimIdx | C: URL-only | D: URL-only, no HTTPS |
|---|---|---|---|---|
| Logistic Regression | 0.9999 | 0.9992 | 0.9962 | 0.9961 |
| Decision Tree | 1.0000 | 0.9993 | 0.9955 | 0.9926 |
| Random Forest | 1.0000 | 0.9998 | 0.9964 | 0.9946 |
| SVM (Linear) | 1.0000 | 0.9998 | 0.9970 | 0.9961 |
| K-Nearest Neighbours | 0.9985 | 0.9972 | 0.9959 | 0.9784 |
| Naive Bayes | 0.9971 | 0.9867 | 0.9253 | 0.6768 |
| Gradient Boosting | 1.0000 | **1.0000** | 0.9970 | 0.9970 |
| AdaBoost | 1.0000 | 0.9999 | 0.9938 | 0.8755 |
| Extra Trees | 1.0000 | 0.9996 | 0.9963 | 0.9948 |
| **Multi-Layer Perceptron** | 0.9999 | 0.9996 | **0.9976** | **0.9976** |

**Missed phishing sites (FN) out of 20,104 phishing sites in the test set**, on set C: MLP 91, Gradient Boosting 117, SVM 121, Random Forest 128, Logistic Regression 144, Naive Bayes 2,565.

### 4.3 Statistical tests (`04_statistical_tests.txt`)
- **Friedman:** the differences between the 10 algorithms are significant on every feature set (p < 0.0001).
- **Set A:** tree ensembles tie at 100%. The top two (Decision Tree and AdaBoost) make *identical* predictions (McNemar p = 1), so the leaking features make the algorithms indistinguishable.
- **Sets C and D:** the MLP ranks 1st in every CV fold. It is significantly better than the runner-up: SVM on C (McNemar p = 0.0009) and Gradient Boosting on D (p = 0.0002).

### 4.4 Computational cost (set A, single core)
- Fastest to train: Naive Bayes (0.15 s), KNN (0.27 s), Decision Tree (0.5 s) and Logistic Regression (0.6 s).
- Slowest to train: AdaBoost (70 s), Random Forest (28 s) and Extra Trees (24 s).
- KNN is slowest at prediction time (8.8 s for 47k records), because it compares each new site with every training site.

### 4.5 Explainability (`05_explainability_summary.txt`)

| Set | Top-3 SHAP features | Share taken by the top feature |
|---|---|---|
| A | URLSimilarityIndex, LineOfCode, IsHTTPS | **77.5%** |
| B | LineOfCode, NoOfSelfRef, IsHTTPS | 18.8% |
| C | IsHTTPS, NoOfOtherSpecialCharsInURL, LetterRatioInURL | 29.7% |
| D | LetterRatioInURL, DomainLength, SpacialCharRatioInURL | 29.1% |

- On set A, SHAP **confirms the leakage**: one feature accounts for over three-quarters of the model's reasoning.
- On sets C and D, the explanations are spread across genuine URL properties. Phishing is associated with more special characters, more digits, longer URLs and missing HTTPS.
- **SHAP vs LIME:** they share only about half of their top-5 features (mean Jaccard 0.52), so the two methods often disagree. SHAP took 2.3 ms per explanation and LIME 162 ms, about 70× slower.

### 4.6 Testing (`tests/test_core.py`): 62 tests, all passing
- **Models:** all 40 models load and give valid probabilities.
- **Input validation:** wrong binary values, out-of-range ratios, negatives, text, NaN and missing values are all rejected, while 500 real records are accepted.
- **Predictions:** correct on known examples, consistent with the probability, and deterministic.
- **Explanations:** SHAP values add up to the model's output (local accuracy); LIME works with any model and is reproducible.
- **User interface:** the Streamlit app runs without errors and its form rejects invalid input.

---

## 5. Main conclusions
1. **PhiUSIIL leaks the label.** With all features, almost any algorithm reaches about 100%, so comparing algorithms on set A is not meaningful.
2. On the realistic URL-only sets (C and D), real differences appear. The **MLP** performs best, followed by Gradient Boosting, SVM and Logistic Regression. Naive Bayes and AdaBoost degrade sharply.
3. **XAI is useful for detecting leakage**, not only for explaining predictions. SHAP exposed the dominance of URLSimilarityIndex immediately.
4. SHAP is faster and, by construction, consistent with the model's output (local accuracy). LIME is model-agnostic but slower, and it agrees with SHAP only partly.

## 6. Limitations (for the Conclusions chapter)
- The legitimate URLs appear to have been collected in a standard `https://www.` form, so even set D may keep some collection bias. Real-world performance is likely to be lower.
- Only one dataset was used. Validating on an independent phishing dataset would test generalisation.
- Hyperparameters were tuned on a 30k subsample to keep run time practical.
- The prototype classifies dataset-format feature records. It does not extract features from a live URL, because some PhiUSIIL features (e.g. URLCharProb, TLDLegitimateProb) depend on the dataset authors' reference statistics.
