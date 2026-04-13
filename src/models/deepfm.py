"""
DeepFM: Deep Factorization Machine for CTR prediction.

Paper: DeepFM: A Factorization-Machine based Neural Network for CTR Prediction
       Guo et al., 2017

Architecture:
- FM component: captures 2nd-order feature interactions
- Deep component: captures high-order feature interactions
- Shared embedding layer between FM and Deep
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List


class FMLayer(nn.Module):
    """Factorization Machine layer for 2nd-order interactions."""
    
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, num_fields, embed_dim)
        Returns: (batch, 1) - FM interaction output
        """
        # sum of squares
        sum_emb = x.sum(dim=1)           # (batch, embed_dim)
        sum_sq = sum_emb ** 2            # (batch, embed_dim)
        # square of sums
        sq_emb = (x ** 2).sum(dim=1)    # (batch, embed_dim)
        
        fm_out = 0.5 * (sum_sq - sq_emb).sum(dim=1, keepdim=True)  # (batch, 1)
        return fm_out


class DeepFM(nn.Module):
    """
    DeepFM model for CTR prediction.
    
    Args:
        feature_dims: dict mapping categorical feature name to vocab size
        num_numeric: number of numeric features
        embed_dim: embedding dimension for categorical features
        hidden_dims: hidden layer sizes for deep component
        dropout: dropout rate
    """
    
    def __init__(
        self,
        feature_dims: Dict[str, int],
        num_numeric: int = 13,
        embed_dim: int = 16,
        hidden_dims: List[int] = [400, 400, 400],
        dropout: float = 0.2
    ):
        super().__init__()
        self.feature_dims = feature_dims
        self.num_numeric = num_numeric
        self.embed_dim = embed_dim
        self.num_cat_fields = len(feature_dims)
        
        # Embeddings for categorical features
        self.embeddings = nn.ModuleDict({
            col: nn.Embedding(dim + 1, embed_dim, padding_idx=0)
            for col, dim in feature_dims.items()
        })
        
        # Linear layer for numeric features
        self.numeric_linear = nn.Linear(num_numeric, embed_dim)
        
        # FM component
        self.fm = FMLayer()
        
        # Deep component
        input_dim = (self.num_cat_fields + 1) * embed_dim  # +1 for numeric
        layers = []
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            input_dim = hidden_dim
        self.deep = nn.Sequential(*layers)
        
        # Output
        self.output = nn.Linear(hidden_dims[-1] + 1, 1)  # +1 from FM
        
        self._init_weights()

    def _init_weights(self):
        for name, param in self.named_parameters():
            if "weight" in name and param.dim() > 1:
                nn.init.xavier_normal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

    def forward(self, numeric: torch.Tensor, categorical: Dict[str, torch.Tensor]):
        """
        numeric: (batch, num_numeric)
        categorical: dict of (batch,) tensors
        Returns: (batch,) logits
        """
        # Embed categorical features
        cat_embeds = []
        for col in self.feature_dims.keys():
            emb = self.embeddings[col](categorical[col])  # (batch, embed_dim)
            cat_embeds.append(emb.unsqueeze(1))           # (batch, 1, embed_dim)
        
        # Embed numeric features
        num_emb = self.numeric_linear(numeric).unsqueeze(1)  # (batch, 1, embed_dim)
        
        # All embeddings: (batch, num_fields+1, embed_dim)
        all_embeds = torch.cat(cat_embeds + [num_emb], dim=1)
        
        # FM component
        fm_out = self.fm(all_embeds)  # (batch, 1)
        
        # Deep component
        flat = all_embeds.view(all_embeds.size(0), -1)  # (batch, fields*embed_dim)
        deep_out = self.deep(flat)                        # (batch, hidden_dims[-1])
        
        # Combine FM + Deep
        combined = torch.cat([fm_out, deep_out], dim=1)
        logits = self.output(combined).squeeze(1)         # (batch,)
        
        return logits
