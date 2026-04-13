"""
Process full Criteo dataset in chunks to avoid OOM.
Fixed: __MISSING__ is now included in encoder classes.
"""
import sys
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
import pickle

sys.path.insert(0, '.')
from src.features.preprocess import NUMERIC_COLS, CATEGORICAL_COLS, ALL_COLS

CHUNK_SIZE = 2_000_000
DATA_PATH = 'data/raw/train.txt'
PROCESSED_DIR = 'data/processed'
os.makedirs(PROCESSED_DIR, exist_ok=True)

print("Step 1: First pass - fit encoders and scaler on 10M sample...")
sample_df = pd.read_csv(DATA_PATH, sep='\t', header=None, names=ALL_COLS, nrows=10_000_000)

for col in NUMERIC_COLS:
    sample_df[col] = sample_df[col].fillna(0).astype(float)
for col in CATEGORICAL_COLS:
    sample_df[col] = sample_df[col].fillna('__MISSING__').astype(str)

for col in NUMERIC_COLS:
    sample_df[col] = np.log1p(sample_df[col].clip(lower=0))

# Fit encoders - make sure __MISSING__ is always included
encoders = {}
for col in CATEGORICAL_COLS:
    le = LabelEncoder()
    values = list(sample_df[col].unique()) 
    if '__MISSING__' not in values:
        values = ['__MISSING__'] + values
    le.fit(values)
    encoders[col] = le

scaler = MinMaxScaler()
scaler.fit(sample_df[NUMERIC_COLS])
del sample_df
print("Encoders and scaler fitted.")

feature_dims = {col: len(enc.classes_) for col, enc in encoders.items()}
with open(f'{PROCESSED_DIR}/encoders.pkl', 'wb') as f:
    pickle.dump(encoders, f)
with open(f'{PROCESSED_DIR}/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
with open(f'{PROCESSED_DIR}/feature_dims.pkl', 'wb') as f:
    pickle.dump(feature_dims, f)
print(f"Artifacts saved. Feature dims sample: {dict(list(feature_dims.items())[:3])}")

# Remove old chunk files if any
for f in os.listdir(PROCESSED_DIR):
    if f.startswith('train_chunk_') or f.startswith('val_chunk_'):
        os.remove(f'{PROCESSED_DIR}/{f}')

print("\nStep 2: Process full dataset in chunks...")
total_rows = 0
chunk_idx = 0

for chunk in pd.read_csv(DATA_PATH, sep='\t', header=None, names=ALL_COLS, chunksize=CHUNK_SIZE):
    chunk_idx += 1
    print(f"  Processing chunk {chunk_idx} ({len(chunk):,} rows)...", end=' ', flush=True)

    for col in NUMERIC_COLS:
        chunk[col] = chunk[col].fillna(0).astype(float)
    for col in CATEGORICAL_COLS:
        chunk[col] = chunk[col].fillna('__MISSING__').astype(str)

    for col in NUMERIC_COLS:
        chunk[col] = np.log1p(chunk[col].clip(lower=0))

    for col in CATEGORICAL_COLS:
        le = encoders[col]
        known = set(le.classes_)
        chunk[col] = chunk[col].apply(lambda x: x if x in known else '__MISSING__')
        chunk[col] = le.transform(chunk[col])

    chunk[NUMERIC_COLS] = scaler.transform(chunk[NUMERIC_COLS])

    train_chunk, val_chunk = train_test_split(chunk, test_size=0.1, random_state=42)
    train_chunk.to_parquet(f'{PROCESSED_DIR}/train_chunk_{chunk_idx:03d}.parquet', index=False)
    val_chunk.to_parquet(f'{PROCESSED_DIR}/val_chunk_{chunk_idx:03d}.parquet', index=False)

    total_rows += len(chunk)
    print(f"Done. Total: {total_rows:,}")

print(f"\nStep 3: Merging chunks...")
train_files = sorted([f for f in os.listdir(PROCESSED_DIR) if f.startswith('train_chunk_')])
val_files = sorted([f for f in os.listdir(PROCESSED_DIR) if f.startswith('val_chunk_')])

print(f"  Merging {len(train_files)} train chunks...")
train_df = pd.concat([pd.read_parquet(f'{PROCESSED_DIR}/{f}') for f in train_files], ignore_index=True)
train_df.to_parquet(f'{PROCESSED_DIR}/train.parquet', index=False)
del train_df

print(f"  Merging {len(val_files)} val chunks...")
val_df = pd.concat([pd.read_parquet(f'{PROCESSED_DIR}/{f}') for f in val_files], ignore_index=True)
val_df.to_parquet(f'{PROCESSED_DIR}/val.parquet', index=False)
del val_df

for f in train_files + val_files:
    os.remove(f'{PROCESSED_DIR}/{f}')

print(f"\nDone! Total rows: {total_rows:,}")
