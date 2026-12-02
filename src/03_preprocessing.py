"""
Step 3 - Preprocessing pipeline (prepares the data for the 10 models).

What this script does:
  1. Removes duplicate URLs (prevents the same website appearing in train and test).
  2. Drops identifier/text columns (FILENAME, URL, Domain, TLD, Title) - they are
     not model features and could leak the answer.
  3. Makes ONE stratified 80:20 train/test split (same class ratio in both parts).
     The test set is locked away and only used for the final evaluation.
  4. Fits a StandardScaler on the TRAINING data only (no information from the test
     set leaks into training) and saves it for the scale-sensitive models
     (Logistic Regression, SVM, KNN, MLP).
  5. Saves the splits and the feature-set definitions (A, B, C) for later scripts.

Run from the project folder:  python src/03_preprocessing.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "PhiUSIIL_Phishing_URL_Dataset.csv"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)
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

df = pd.read_csv(DATA, encoding_errors="replace")
n_raw = len(df)
df = df.drop_duplicates(subset="URL").reset_index(drop=True)

features = [c for c in df.columns if c not in ID_COLS + ["label"]]
X, y = df[features], df["label"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)

scaler = StandardScaler().fit(X_train)  # fitted on training data only

X_train.assign(label=y_train).to_csv(OUT / "train.csv", index=False)
X_test.assign(label=y_test).to_csv(OUT / "test.csv", index=False)
joblib.dump(scaler, OUT / "scaler_all_features.joblib")
# URL/title of each test record, row-aligned with test.csv - only used for display in the prototype
df.loc[X_test.index, ["URL", "Domain", "Title"]].to_csv(OUT / "test_meta.csv", index=False)

feature_sets = {
    "A_all": features,
    "B_no_URLSimilarityIndex": [f for f in features if f != "URLSimilarityIndex"],
    "C_url_only": URL_ONLY,
    # IsHTTPS is 1 for every legitimate site (a collection artefact), so D tests
    # how well the URL-only models do without it.
    "D_url_only_no_https": [f for f in URL_ONLY if f != "IsHTTPS"],
}
(OUT / "feature_sets.json").write_text(json.dumps(feature_sets, indent=2))

summary = (
    f"Raw rows: {n_raw:,}\n"
    f"After removing duplicate URLs: {len(df):,}\n"
    f"Features used: {len(features)} numeric (identifiers dropped: {', '.join(ID_COLS)})\n"
    f"Train: {len(X_train):,} rows ({y_train.eq(0).mean():.1%} phishing)\n"
    f"Test:  {len(X_test):,} rows ({y_test.eq(0).mean():.1%} phishing)\n"
    f"Feature sets: " + ", ".join(f"{k} ({len(v)})" for k, v in feature_sets.items())
)
(ROOT / "outputs" / "tables" / "03_preprocessing_summary.txt").write_text(summary, encoding="utf-8")
print(summary)
