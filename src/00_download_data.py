"""
Step 0 - Download the PhiUSIIL Phishing URL Dataset from the UCI Machine Learning Repository.

Source:  https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset  (CC BY 4.0)
Paper:   Prasad, A. and Chandra, S. (2024) Computers & Security, 136, 103545.

Run from the project folder:  python src/00_download_data.py
"""
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)
URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
CSV = DATA / "PhiUSIIL_Phishing_URL_Dataset.csv"

if CSV.exists():
    print(f"Dataset already present: {CSV}")
else:
    zip_path = DATA / "phiusiil.zip"
    print("Downloading the dataset from UCI...")
    urllib.request.urlretrieve(URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DATA)
    print(f"Saved {CSV} ({CSV.stat().st_size / 1e6:.1f} MB)")
