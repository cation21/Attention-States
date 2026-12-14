"""EEG and body encoders. Small on purpose: ~1-2M parameters, trains in minutes on one T4.

Each encoder returns (features, projection): features (256-d) are what the frozen readouts use;
projections (128-d, L2-normalised) live in the shared contrastive space.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def _block(c_in: int, c_out: int, k: int, stride: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv1d(c_in, c_out, k, stride, padding=k // 2, bias=False),
                         nn.BatchNorm1d(c_out), nn.GELU())


class AttnPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, x):                 # x [B, D, T]
        x = x.transpose(1, 2)             # [B, T, D]
        w = torch.softmax(self.score(x), dim=1)
        return (w * x).sum(1)


class Head(nn.Module):
    def __init__(self, dim: int, out: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, out))

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


class EEGEncoder(nn.Module):
    """[B, C, 2560] (10 s at 256 Hz) -> spatial mixing -> strided temporal convs -> attention pool."""

    def __init__(self, n_channels: int, width: int = 128, feat_dim: int = 256, proj_dim: int = 128,
                 dropout: float = 0.1):
        super().__init__()
        self.spatial = nn.Sequential(nn.Conv1d(n_channels, width, 1, bias=False), nn.BatchNorm1d(width), nn.GELU())
        self.temporal = nn.Sequential(
            _block(width, width, 15, 2),        # 1280
            _block(width, width, 9, 2),         # 640
            _block(width, width * 2, 9, 2),     # 320
            _block(width * 2, width * 2, 7, 2), # 160
            _block(width * 2, feat_dim, 5, 2),  # 80 steps, ~8 Hz
            nn.Dropout(dropout),
        )
        self.pool = AttnPool(feat_dim)
        self.head = Head(feat_dim, proj_dim)

    def forward(self, x):
        h = self.pool(self.temporal(self.spatial(x)))
        return h, self.head(h)


class BodyEncoder(nn.Module):
    """Cardiac [B, 2, 40] (IBI z-score + validity at 4 Hz) or GSR [B, 1, 40]."""

    def __init__(self, in_ch: int = 2, width: int = 64, feat_dim: int = 128, proj_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(_block(in_ch, width, 5, 1), _block(width, width, 5, 2),
                                 _block(width, feat_dim, 3, 2))
        self.pool = AttnPool(feat_dim)
        self.head = Head(feat_dim, proj_dim)

    def forward(self, x):
        h = self.pool(self.net(x))
        return h, self.head(h)


def augment_eeg(x: torch.Tensor, p_drop: float = 0.1, noise: float = 0.05) -> torch.Tensor:
    """Amplitude scaling, random channel dropout, small Gaussian noise (training only)."""
    b, c, _ = x.shape
    scale = torch.empty(b, 1, 1, device=x.device).uniform_(0.8, 1.2)
    keep = (torch.rand(b, c, 1, device=x.device) > p_drop).float()
    return x * scale * keep + noise * torch.randn_like(x)
