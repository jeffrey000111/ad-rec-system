"""
DCN-v2: Deep & Cross Network V2 for CTR prediction.

Paper: DCN V2: Improved Deep & Cross Network and Practical Lessons
       Wang et al., 2021 (Google)

Architecture:
- Cross network: explicit bounded-degree feature interactions
- Deep network: implicit high-order feature interactions
- Stacked or parallel combination
"""
import torch
import torch.nn as nn
from typing import Dict, List


class CrossLayer(nn.Module):
    """Single cross layer: x_{l+1} = x_0 * W * x_l + b + x_l"""
    
    def __init__(self, input_dim: int):
        super().__init__()
        self.W = nn.Linear(input_dim, input_dim, bias=True)

    def forward(self, x0: torch.Tensor, xl: torch.Tensor) -> torch.Tensor:
        return x0 * self.W(xl) + xl


class CrossNetwork(nn.Module):
    """Stack of cross layers."""
    
    def __init__(self, input_dim: int, num_layers: int = 3):
        super().__init__()
        self.layers = nn.ModuleList([CrossLayer(input_dim) for _ in range(num_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = x
        for layer in self.layers:
            x = layer(x0, x)
        return x


class DCNV2(nn.Module):
    """
    DCN-v2 for CTR prediction (parallel structure).
    
    Args:
        feature_dims: dict mapping categorical feature name to vocab size
        num_numeric: number of numeric features
        embed_dim: embedding dimension
        num_cross_layers: number of cross network layers
        hidden_dims: deep network hidden sizes
        dropout: dropout rate
    """
    
    def __init__(
        self,
        feature_dims: Dict[str, int],
        num_numeric: int = 13,
        embed_dim: int = 16,
        num_cross_layers: int = 3,
        hidden_dims: List[int] = [400, 400, 400],
        dropout: float = 0.2
    ):
        super().__init__()
        self.feature_dims = feature_dims
        self.embed_dim = embed_dim
        
        # Embeddings
        self.embeddings = nn.ModuleDict({
            col: nn.Embedding(dim + 1, embed_dim, padding_idx=0)
            for col, dim in feature_dims.items()
        })
        self.numeric_linear = nn.Linear(num_numeric, embed_dim)
        
        input_dim = (len(feature_dims) + 1) * embed_dim
        
        # Cross network
        self.cross_net = CrossNetwork(input_dim, num_cross_layers)
        
        # Deep network
        layers = []
        in_dim = input_dim
        for h in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            in_dim = h
        self.deep = nn.Sequential(*layers)
        
        # Output: concatenate cross + deep outputs
        self.output = nn.Linear(input_dim + hidden_dims[-1], 1)
        
        self._init_weights()

    def _init_weights(self):
        for name, param in self.named_parameters():
            if "weight" in name and param.dim() > 1:
                nn.init.xavier_normal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

    def forward(self, numeric: torch.Tensor, categorical: Dict[str, torch.Tensor]):
        cat_embeds = [
            self.embeddings[col](categorical[col]).unsqueeze(1)
            for col in self.feature_dims.keys()
        ]
        num_emb = self.numeric_linear(numeric).unsqueeze(1)
        all_embeds = torch.cat(cat_embeds + [num_emb], dim=1)
        flat = all_embeds.view(all_embeds.size(0), -1)
        
        cross_out = self.cross_net(flat)
        deep_out = self.deep(flat)
        
        combined = torch.cat([cross_out, deep_out], dim=1)
        logits = self.output(combined).squeeze(1)
        return logits
