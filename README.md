# Ad Recommendation System: CTR/CVR Prediction & Ranking Pipeline

End-to-end ad recommendation system built on the Criteo dataset (45M+ records), featuring three deep learning models for click-through rate and conversion rate prediction, served via a low-latency FastAPI endpoint.

## Results

| Model | AUC | Logloss | Notes |
|-------|-----|---------|-------|
| DeepFM | 0.7965 | 0.4503 | Baseline |
| DCN-v2 | 0.7995 | 0.4473 | +0.38% vs DeepFM |
| ESMM (CTR tower) | **0.8095** | **0.4424** | +1.63% vs DeepFM |

API serving latency: **~13ms avg, <20ms p99** (GPU, post-warmup)

## Tech Stack

- **Models**: PyTorch — DeepFM, DCN-v2, ESMM (multi-task)
- **Data**: Criteo Display Advertising Dataset, 45.8M rows, 11GB
- **Serving**: FastAPI + Uvicorn, batched GPU inference
- **Infra**: Docker, AWS (deployment-ready)

## Project Structure

```
ad_rec_system/
├── src/
│   ├── models/
│   │   ├── deepfm.py          # DeepFM implementation
│   │   ├── dcnv2.py           # DCN-v2 implementation
│   │   └── esmm.py            # ESMM multi-task (CTR + CVR)
│   ├── training/
│   │   ├── train_ctr.py       # Training loop for DeepFM / DCN-v2
│   │   └── train_esmm.py      # Training loop for ESMM
│   ├── evaluation/
│   │   └── metrics.py         # AUC, Logloss evaluation
│   └── serving/
│       └── api.py             # FastAPI serving endpoint
├── data/
│   ├── raw/                   # Criteo train.txt (not tracked, 11GB)
│   └── processed/             # Parquet chunks + encoders (not tracked)
├── checkpoints/               # Saved model weights (not tracked)
├── Dockerfile
├── requirements.txt
└── README.md
```

## Models

### DeepFM
Combines factorization machines (FM) for low-order feature interactions with a deep neural network for high-order interactions. Serves as the CTR baseline.

### DCN-v2 (Deep & Cross Network v2)
Uses a cross network to explicitly model bounded-degree feature interactions. Outperforms DeepFM by +0.38% AUC with comparable parameter count.

### ESMM (Entire Space Multi-Task Model)
Addresses CVR sample selection bias (Alibaba, SIGIR 2018) by jointly training CTR and CTCVR tasks on the full impression space rather than only clicked samples. The CTR tower achieves 0.8095 AUC, the strongest result in this project.

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare data
Download the [Criteo Display Advertising Dataset](https://www.kaggle.com/c/criteo-display-ad-challenge) and place `train.txt` in `data/raw/`.

```bash
python reprocess_chunked_v2.py
```

### 3. Train models
```bash
# DeepFM
python src/training/train_ctr.py --model deepfm --epochs 5 --batch_size 4096 --lr 0.001

# DCN-v2
python src/training/train_ctr.py --model dcnv2 --epochs 3 --batch_size 4096 --lr 0.001

# ESMM
python src/training/train_esmm.py --epochs 3 --batch_size 4096 --lr 0.001
```

### 4. Serve
```bash
python -m uvicorn src.serving.api:app --host 0.0.0.0 --port 8000
```

### 5. Predict
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"numeric": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3],
       "categorical": {"C1": "a", "C2": "b", "C3": "c", "C4": "d", "C5": "e",
                       "C6": "f", "C7": "g", "C8": "h", "C9": "i", "C10": "j",
                       "C11": "k", "C12": "l", "C13": "m", "C14": "n", "C15": "o",
                       "C16": "p", "C17": "q", "C18": "r", "C19": "s", "C20": "t",
                       "C21": "u", "C22": "v", "C23": "w", "C24": "x", "C25": "y", "C26": "z"}}'
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check, model status |
| POST | `/predict` | Single sample CTR prediction |
| POST | `/predict/batch` | Batched CTR prediction (true GPU batching) |

## Docker

```bash
docker build -t ad-rec-system .
docker run -p 8000:8000 --gpus all ad-rec-system
```

## References

- [DeepFM: A Factorization-Machine based Neural Network for CTR Prediction](https://arxiv.org/abs/1703.04247)
- [DCN V2: Improved Deep & Cross Network](https://arxiv.org/abs/2008.13535)
- [Entire Space Multi-Task Model (ESMM)](https://arxiv.org/abs/1804.07931)
- [Criteo Display Advertising Challenge](https://www.kaggle.com/c/criteo-display-ad-challenge)
