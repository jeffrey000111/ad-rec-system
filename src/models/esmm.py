"""
ESMM: Entire Space Multi-Task Model for CVR prediction.

Paper: Entire Space Multi-Task Model: An Effective Approach for Estimating
       Post-Click Conversion Rate (Alibaba, SIGIR 2018)

Key insight: CVR suffers from sample selection bias (only clicked items have CVR labels).
ESMM trains CTR and CTCVR jointly in the entire impression space:
    p(CTR) = click | impression
    p(CVR) = convert | click, impression  <- what we want
    p(CTCVR) = p(CTR) x p(CVR) = convert | impression  <- observable

Loss = BCE(CTR) + BCE(CTCVR)
"""
import torch
import torch.nn as nn
from typing import Dict, List


class Tower(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: List[int], dropout: float = 0.2):
        super().__init__()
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
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


class ESMM(nn.Module):
    def __init__(
        self,
        feature_dims: Dict[str, int],
        num_numeric: int = 13,
        embed_dim: int = 16,
        hidden_dims: List[int] = [400, 400],
        dropout: float = 0.2
    ):
        super().__init__()
        self.feature_dims = feature_dims

        self.embeddings = nn.ModuleDict({
            col: nn.Embedding(dim + 1, embed_dim, padding_idx=0)
            for col, dim in feature_dims.items()
        })
        self.numeric_linear = nn.Linear(num_numeric, embed_dim)

        input_dim = (len(feature_dims) + 1) * embed_dim

        self.ctr_tower = Tower(input_dim, hidden_dims, dropout)
        self.cvr_tower = Tower(input_dim, hidden_dims, dropout)

    def forward(self, numeric: torch.Tensor, categorical: Dict[str, torch.Tensor]):
        cat_embeds = [
            self.embeddings[col](categorical[col]).unsqueeze(1)
            for col in self.feature_dims.keys()
        ]
        num_emb = self.numeric_linear(numeric).unsqueeze(1)
        all_embeds = torch.cat(cat_embeds + [num_emb], dim=1)
        flat = all_embeds.view(all_embeds.size(0), -1)

        ctr_logit = self.ctr_tower(flat)
        cvr_logit = self.cvr_tower(flat)

        ctr_pred = torch.sigmoid(ctr_logit)
        cvr_pred = torch.sigmoid(cvr_logit)
        ctcvr_pred = ctr_pred * cvr_pred

        return ctr_pred, cvr_pred, ctcvr_pred


def esmm_loss(
    ctr_pred: torch.Tensor,
    ctcvr_pred: torch.Tensor,
    ctr_label: torch.Tensor,
    ctcvr_label: torch.Tensor
) -> torch.Tensor:
    """
    ESMM loss = BCE(CTR) + BCE(CTCVR)
    Autocast-safe: manual BCE with clamp instead of nn.BCELoss.
    """
    eps = 1e-7
    ctr_pred = ctr_pred.float().clamp(eps, 1 - eps)
    ctcvr_pred = ctcvr_pred.float().clamp(eps, 1 - eps)
    ctr_label = ctr_label.float()
    ctcvr_label = ctcvr_label.float()

    loss_ctr = -(ctr_label * torch.log(ctr_pred) + (1 - ctr_label) * torch.log(1 - ctr_pred)).mean()
    loss_ctcvr = -(ctcvr_label * torch.log(ctcvr_pred) + (1 - ctcvr_label) * torch.log(1 - ctcvr_pred)).mean()
    return loss_ctr + loss_ctcvr
