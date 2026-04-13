"""
Criteo dataset preprocessing and feature engineering.

Criteo format:
- Column 0: label (0/1)
- Columns 1-13: numeric features (I1-I13)
- Columns 14-39: categorical features (C1-C26)
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
import pickle
import os

NUMERIC_COLS = [f"I{i}" for i in range(1, 14)]
CATEGORICAL_COLS = [f"C{i}" for i in range(1, 27)]
ALL_COLS = ["label"] + NUMERIC_COLS + CATEGORICAL_COLS


def load_criteo(filepath: str, nrows: int = None) -> pd.DataFrame:
    """Load Criteo TSV file."""
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(
        filepath,
        sep="\t",
        header=None,
        names=ALL_COLS,
        nrows=nrows
    )
    print(f"Loaded {len(df):,} rows")
    return df


def preprocess(df: pd.DataFrame, encoders: dict = None, scaler=None, fit: bool = True):
    """
    Preprocess Criteo data:
    - Fill missing values
    - Encode categorical features
    - Normalize numeric features
    
    Returns: processed df, encoders, scaler
    """
    df = df.copy()
    
    # Fill missing values
    for col in NUMERIC_COLS:
        df[col] = df[col].fillna(0).astype(float)
    for col in CATEGORICAL_COLS:
        df[col] = df[col].fillna("__MISSING__").astype(str)

    # Clip numeric outliers (log transform)
    for col in NUMERIC_COLS:
        df[col] = np.log1p(df[col].clip(lower=0))

    if fit:
        encoders = {}
        for col in CATEGORICAL_COLS:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            encoders[col] = le

        scaler = MinMaxScaler()
        df[NUMERIC_COLS] = scaler.fit_transform(df[NUMERIC_COLS])
    else:
        # Apply existing encoders
        for col in CATEGORICAL_COLS:
            le = encoders[col]
            # Handle unseen categories
            known = set(le.classes_)
            df[col] = df[col].apply(lambda x: x if x in known else "__MISSING__")
            df[col] = le.transform(df[col])
        df[NUMERIC_COLS] = scaler.transform(df[NUMERIC_COLS])

    return df, encoders, scaler


def get_feature_dims(encoders: dict) -> dict:
    """Get vocabulary sizes for embedding layers."""
    return {col: len(enc.classes_) for col, enc in encoders.items()}


def save_artifacts(encoders, scaler, feature_dims, save_dir: str = "data/processed"):
    os.makedirs(save_dir, exist_ok=True)
    with open(f"{save_dir}/encoders.pkl", "wb") as f:
        pickle.dump(encoders, f)
    with open(f"{save_dir}/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open(f"{save_dir}/feature_dims.pkl", "wb") as f:
        pickle.dump(feature_dims, f)
    print(f"Artifacts saved to {save_dir}/")


def load_artifacts(save_dir: str = "data/processed"):
    with open(f"{save_dir}/encoders.pkl", "rb") as f:
        encoders = pickle.load(f)
    with open(f"{save_dir}/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(f"{save_dir}/feature_dims.pkl", "rb") as f:
        feature_dims = pickle.load(f)
    return encoders, scaler, feature_dims


if __name__ == "__main__":
    # Example: process first 1M rows for quick testing
    df = load_criteo("data/raw/train.txt", nrows=1_000_000)
    df, encoders, scaler = preprocess(df, fit=True)
    feature_dims = get_feature_dims(encoders)

    # Split
    train_df, val_df = train_test_split(df, test_size=0.1, random_state=42)
    train_df.to_parquet("data/processed/train.parquet", index=False)
    val_df.to_parquet("data/processed/val.parquet", index=False)
    save_artifacts(encoders, scaler, feature_dims)
    print(f"Train: {len(train_df):,}, Val: {len(val_df):,}")
    print(f"Feature dims sample: {dict(list(feature_dims.items())[:3])}")
