"""
Train ESMM model for CTR + CVR joint prediction.

Since Criteo only has CTR labels, we simulate CTCVR labels:
- For clicked samples (label=1): 30% chance of conversion (CTCVR=1)
- For non-clicked samples (label=0): CTCVR=0 (can't convert without click)

This simulates real e-commerce where ~30% of clicks lead to purchase.
"""
import os
import sys
import time
import glob
import pickle
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from sklearn.metrics import roc_auc_score, log_loss

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
from src.models.esmm import ESMM, esmm_loss
from src.features.preprocess import NUMERIC_COLS, CATEGORICAL_COLS

CVR_RATE = 0.30  # 30% of clicks convert


class ESMMDataset(Dataset):
    def __init__(self, df: pd.DataFrame, seed: int = 42):
        np.random.seed(seed)
        self.ctr_labels = torch.FloatTensor(df["label"].values)
        
        # Simulate CTCVR: clicked AND converted
        ctcvr = np.zeros(len(df), dtype=np.float32)
        clicked_mask = df["label"].values == 1
        n_clicked = clicked_mask.sum()
        convert_mask = np.random.random(n_clicked) < CVR_RATE
        ctcvr[clicked_mask] = convert_mask.astype(np.float32)
        self.ctcvr_labels = torch.FloatTensor(ctcvr)
        
        self.numeric = torch.FloatTensor(df[NUMERIC_COLS].values.astype(np.float32))
        self.categorical = {
            col: torch.LongTensor(df[col].values.astype(np.int64))
            for col in CATEGORICAL_COLS
        }

    def __len__(self):
        return len(self.ctr_labels)

    def __getitem__(self, idx):
        return (
            self.numeric[idx],
            {col: self.categorical[col][idx] for col in self.categorical},
            self.ctr_labels[idx],
            self.ctcvr_labels[idx]
        )


def load_chunks(pattern: str) -> Dataset:
    files = sorted(glob.glob(pattern))
    if not files:
        single = pattern.replace('_chunk_*', '')
        if os.path.exists(single):
            files = [single]
    print(f"  Loading {len(files)} file(s)...")
    datasets = []
    for f in files:
        df = pd.read_parquet(f)
        datasets.append(ESMMDataset(df))
        del df
    if len(datasets) == 1:
        return datasets[0]
    return ConcatDataset(datasets)


def evaluate(model, loader, device):
    model.eval()
    ctr_preds, ctr_labels = [], []
    ctcvr_preds, ctcvr_labels = [], []
    
    with torch.no_grad():
        for numeric, categorical, ctr_label, ctcvr_label in loader:
            numeric = numeric.to(device)
            categorical = {k: v.to(device) for k, v in categorical.items()}
            
            ctr_pred, cvr_pred, ctcvr_pred = model(numeric, categorical)
            
            ctr_preds.extend(ctr_pred.cpu().float().numpy())
            ctr_labels.extend(ctr_label.numpy())
            ctcvr_preds.extend(ctcvr_pred.cpu().float().numpy())
            ctcvr_labels.extend(ctcvr_label.numpy())
    
    ctr_auc = roc_auc_score(ctr_labels, ctr_preds)
    ctr_ll = log_loss(ctr_labels, ctr_preds)
    ctcvr_auc = roc_auc_score(ctcvr_labels, ctcvr_preds)
    
    return ctr_auc, ctr_ll, ctcvr_auc


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading train data...")
    train_ds = load_chunks("data/processed/train_chunk_*.parquet")
    print(f"  Train samples: {len(train_ds):,}")

    print("Loading val data...")
    val_ds = load_chunks("data/processed/val_chunk_*.parquet")
    print(f"  Val samples: {len(val_ds):,}")

    with open("data/processed/feature_dims.pkl", "rb") as f:
        feature_dims = pickle.load(f)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, num_workers=2, pin_memory=True)

    model = ESMM(
        feature_dims=feature_dims,
        num_numeric=13,
        embed_dim=args.embed_dim,
        hidden_dims=args.hidden_dims,
        dropout=args.dropout
    ).to(device)
    print(f"Model: ESMM, Params: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler('cuda') if device.type == "cuda" else None

    best_ctr_auc = 0
    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        total_loss = 0

        for numeric, categorical, ctr_label, ctcvr_label in train_loader:
            numeric = numeric.to(device)
            categorical = {k: v.to(device) for k, v in categorical.items()}
            ctr_label = ctr_label.to(device)
            ctcvr_label = ctcvr_label.to(device)

            optimizer.zero_grad()
            if scaler:
                with torch.amp.autocast('cuda'):
                    ctr_pred, cvr_pred, ctcvr_pred = model(numeric, categorical)
                    loss = esmm_loss(ctr_pred, ctcvr_pred, ctr_label, ctcvr_label)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                ctr_pred, cvr_pred, ctcvr_pred = model(numeric, categorical)
                loss = esmm_loss(ctr_pred, ctcvr_pred, ctr_label, ctcvr_label)
                loss.backward()
                optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        ctr_auc, ctr_ll, ctcvr_auc = evaluate(model, val_loader, device)
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        elapsed = time.time() - t0

        print(f"Epoch {epoch}/{args.epochs} | Loss: {avg_loss:.4f} | CTR AUC: {ctr_auc:.4f} | CTR Logloss: {ctr_ll:.4f} | CTCVR AUC: {ctcvr_auc:.4f} | LR: {current_lr:.6f} | Time: {elapsed:.1f}s")

        if ctr_auc > best_ctr_auc:
            best_ctr_auc = ctr_auc
            torch.save(model.state_dict(), "checkpoints/esmm_best.pt")
            print(f"  -> Saved best model (CTR AUC: {best_ctr_auc:.4f})")

    print(f"\nBest CTR AUC: {best_ctr_auc:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--embed_dim", type=int, default=16)
    parser.add_argument("--hidden_dims", type=int, nargs="+", default=[400, 400])
    parser.add_argument("--dropout", type=float, default=0.2)
    args = parser.parse_args()
    main(args)
