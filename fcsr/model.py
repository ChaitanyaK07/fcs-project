"""
PyTorch port of the fluotracify `unet_1d_alt2` structure (Seltmann et al., Fig. 3A):
per level 2x [Conv1D(k=3, same) -> Norm -> ReLU], MaxPool(pool_size); filters
double per level; decoder ConvTranspose1D(stride=pool_size) + skip concat +
2x conv block; 1x1 conv + sigmoid. Input is padded to a multiple of
pool_size**n_levels and cropped back.

Deviation flag: written from the paper's description, not diffed line-by-line
against build_model.py. `norm="batch"` reproduces the original BatchNorm;
`norm="group"` is the note's recommended GroupNorm.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _norm(kind, c):
    if kind == "batch":
        return nn.BatchNorm1d(c)
    if kind == "group":
        return nn.GroupNorm(min(8, c), c)
    return nn.Identity()


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, norm):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(cin, cout, 3, padding=1), _norm(norm, cout), nn.ReLU(inplace=True),
            nn.Conv1d(cout, cout, 3, padding=1), _norm(norm, cout), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class UNet1D(nn.Module):
    def __init__(self, n_levels=5, first_filters=64, pool_size=2, norm="batch", max_filters=512):
        super().__init__()
        self.n_levels, self.pool = n_levels, pool_size
        ch = [min(first_filters * 2 ** i, max_filters) for i in range(n_levels + 1)]
        self.enc = nn.ModuleList()
        cin = 1
        for i in range(n_levels):
            self.enc.append(ConvBlock(cin, ch[i], norm)); cin = ch[i]
        self.bottleneck = ConvBlock(cin, ch[n_levels], norm)
        self.up, self.dec = nn.ModuleList(), nn.ModuleList()
        cin = ch[n_levels]
        for i in reversed(range(n_levels)):
            self.up.append(nn.ConvTranspose1d(cin, ch[i], pool_size, stride=pool_size))
            self.dec.append(ConvBlock(2 * ch[i], ch[i], norm)); cin = ch[i]
        self.head = nn.Conv1d(cin, 1, 1)

    def forward(self, x):                       # x: (B, 1, L) -> logits (B, 1, L)
        L = x.shape[-1]
        m = self.pool ** self.n_levels
        pad = (-L) % m
        if pad:
            x = F.pad(x, (0, pad), mode="replicate")
        skips = []
        for blk in self.enc:
            x = blk(x); skips.append(x); x = F.max_pool1d(x, self.pool)
        x = self.bottleneck(x)
        for up, blk, s in zip(self.up, self.dec, reversed(skips)):
            x = blk(torch.cat([up(x), s], 1))
        return self.head(x)[..., :L]


def bce_dice_loss(logits, y, reduction="mean", eps=1.0, pooled=True):
    """BCE + (1 - soft Dice).

    pooled=True (default) computes Dice over the whole batch. Per-sample Dice is
    degenerate on crops with an empty mask: any predicted mass drives it to ~0,
    so the loss sits at ~1 regardless of model quality. That made the game's
    payoff track "fraction of empty crops" instead of segmentation difficulty
    (found in pilot v1; see RESULTS.md). reduction="none" with pooled=True
    returns per-sample BCE + the batch-pooled Dice term.
    """
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none").mean((1, 2))
    p = torch.sigmoid(logits)
    if pooled:
        dice = (2 * (p * y).sum() + eps) / (p.sum() + y.sum() + eps)
    else:
        dice = (2 * (p * y).sum((1, 2)) + eps) / (p.sum((1, 2)) + y.sum((1, 2)) + eps)
    loss = bce + (1 - dice)
    return loss.mean() if reduction == "mean" else loss
