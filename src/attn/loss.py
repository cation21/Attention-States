"""Symmetric InfoNCE (CLIP-style) with a negative mask.

Positives: EEG and body signal from the same window (the diagonal).
Negatives: other windows from the same person/session that are at least
`neg_exclusion` seconds away. Masked entries get -inf before the softmax.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class MaskedInfoNCE(nn.Module):
    def __init__(self, init_temperature: float = 0.07, learn_temperature: bool = True):
        super().__init__()
        t = torch.tensor(math.log(1 / init_temperature))
        self.logit_scale = nn.Parameter(t) if learn_temperature else nn.Parameter(t, requires_grad=False)

    def forward(self, za: torch.Tensor, zb: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """za, zb: [B, D] L2-normalised. mask: [B, B] bool, True = not a valid negative."""
        scale = self.logit_scale.clamp(max=math.log(100)).exp()
        logits = scale * za.float() @ zb.float().T
        if mask is not None:
            logits = logits.masked_fill(mask, float("-inf"))
        target = torch.arange(len(za), device=za.device)
        return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))
