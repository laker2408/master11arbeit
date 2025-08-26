# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalTriplet(nn.Module):
    """
    Triplet hinge: raw = ReLU(d_ap - d_an + m)

    两种权重模式：
      mode='pos'：w = (1 - exp(-d_ap / tau))^gamma   # 正样本聚焦（推荐，大旋转更贴题）
      mode='raw'：w = (1 - exp(-raw  / tau))^gamma   # 原始 focal-triplet 形式

    参数：
      margin: float         # L2 归一化 + 平方距离建议 0.3~0.5
      gamma : float         # 2~6
      tau   : float         # 0.3~0.8，防止早饱和
      squared: bool         # True=平方距离（更平滑），False=欧氏
      detach_weight: bool   # True 更稳（权重不回传）
      mode  : 'pos'|'raw'
    """
    def __init__(self, margin=0.4, gamma=4.0, tau=0.5,
                 squared=True, detach_weight=True, mode='pos', eps=1e-9):
        super().__init__()
        assert mode in ('pos', 'raw')
        self.m = float(margin)
        self.g = float(gamma)
        self.tau = float(tau)
        self.squared = bool(squared)
        self.detach_weight = bool(detach_weight)
        self.mode = mode
        self.eps = float(eps)

    def _dist(self, x, y):
        if self.squared:
            return ((x - y) ** 2).sum(dim=1)
        return F.pairwise_distance(x, y, p=2, eps=self.eps)

    def forward(self, a, p, n):
        d_ap = self._dist(a, p)
        d_an = self._dist(a, n)
        raw  = F.relu(d_ap - d_an + self.m)

        x = (d_ap if self.mode == 'pos' else raw)
        if self.detach_weight:
            x = x.detach()

        # 数值稳定：1 - exp(-x/tau) = -expm1(-x/tau)
        w = (-torch.expm1(-x / self.tau)).clamp_(0.0, 1.0).pow(self.g)
        return (w * raw).mean()
