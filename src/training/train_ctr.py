"""
Training script for CTR models (DeepFM / DCN-v2).
Fixed: CosineAnnealingLR instead of ReduceLROnPlateau for stable training.
"""
import argparse
import os
import time
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, log_loss
import pickle

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.models.deepfm import DeepFM
from src.models.dcnv2 import DCNV2
from src.features.preprocess import NUMERIC_COLS, CATEGORICAL_COLS


class CriteoDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.labels = torch.FloatTensor(df["label"].values)
        self.numeric = torch.FloatTensor(df[NUMERIC_COLS].values)
        self.categorical = {
            col: torch.LongTensor(df[col].values)
            for col in CATEGORICAL_COLS
        }

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return (
            self.numeric[idx],
            {col: self.categorical[col][idx] for col in self.categorical},
            self.labels[idx]
        )


def train_epoch(model, loader, optimizer, criterion, device, scaler=None):
    model.train()
    total_loss = 0
    for numeric, categorical, labels in loader:
        numeric = numeric.to(device)
        categorical = {k: v.to(device) for k, v in categorical.items()}
        labels = labels.to(device)

        optimizer.zero_grad()
        if scaler:
            with torch.amp.autocast('cuda'):
                logits = model(numeric, categorical)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(numeric, categorical)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for numeric, categorical, labels in loader:
            numeric = numeric.to(device)
            categorical = {k: v.to(device) for k, v in categorical.items()}
            logits = model(numeric, categorical)
            preds = torch.sigmoid(logits).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    auc = roc_auc_score(all_labels, all_preds)
    ll = log_loss(all_labels, all_preds)
    return auc, ll


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading data...")
    train_df = pd.read_parquet("data/processed/train.parquet")
    val_df = pd.read_parquet("data/processed/val.parquet")

    with open("data/processed/feature_dims.pkl", "rb") as f:
        feature_dims = pickle.load(f)

    train_ds = CriteoDataset(train_df)
    val_ds = CriteoDataset(val_df)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, num_workers=4, pin_memory=True)

    model_cls = DeepFM if args.model == "deepfm" else DCNV2
    model = model_cls(
        feature_dims=feature_dims,
        num_numeric=13,
        embed_dim=args.embed_dim,
        hidden_dims=args.hidden_dims,
        dropout=args.dropout
    ).to(device)
    print(f"Model: {args.model}, Params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    # CosineAnnealing: smoothly decays LR, much more stable than ReduceLROnPlateau
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler('cuda') if device.type == "cuda" else None

    best_auc = 0
    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, scaler)
        auc, ll = evaluate(model, val_loader, device)
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        elapsed = time.time() - t0

        print(f"Epoch {epoch}/{args.epochs} | Loss: {train_loss:.4f} | AUC: {auc:.4f} | Logloss: {ll:.4f} | LR: {current_lr:.6f} | Time: {elapsed:.1f}s")

        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), f"checkpoints/{args.model}_best.pt")
            print(f"  -> Saved best model (AUC: {best_auc:.4f})")

    print(f"\nBest AUC: {best_auc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["deepfm", "dcnv2"], default="deepfm")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--embed_dim", type=int, default=16)
    parser.add_argument("--hidden_dims", type=int, nargs="+", default=[400, 400, 400])
    parser.add_argument("--dropout", type=float, default=0.2)
    args = parser.parse_args()
    main(args)
