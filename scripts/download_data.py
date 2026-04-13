"""
Download Criteo Display Advertising Dataset from Kaggle.

Instructions:
1. pip install kaggle
2. Place kaggle.json in ~/.kaggle/
3. Run: python scripts/download_data.py

Dataset: https://www.kaggle.com/c/criteo-display-ad-challenge/data
- train.csv: ~45M rows, 40 features (13 numeric + 26 categorical)
- Label: 1 = clicked, 0 = not clicked
"""
import os
import subprocess

DATA_DIR = "data/raw"
os.makedirs(DATA_DIR, exist_ok=True)

def download_criteo():
    print("Downloading Criteo dataset...")
    cmd = f"kaggle competitions download -c criteo-display-ad-challenge -p {DATA_DIR}"
    subprocess.run(cmd, shell=True, check=True)
    subprocess.run(f"unzip {DATA_DIR}/*.zip -d {DATA_DIR}/", shell=True)
    print(f"Done! Data saved to {DATA_DIR}/")

if __name__ == "__main__":
    download_criteo()
