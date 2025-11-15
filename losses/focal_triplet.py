# losses/focal_triplet.py
# -*- coding: utf-8 -*-
"""
Focal Triplet Loss（单 p 基线 + 批量多 p 扩展）
- FocalTriplet:   逐样本 (a,p,n)，兼容你现有训练脚本的调用方式
- BatchFocalTriplet:  批量版本，使用 fid 在一个 batch 内做多正样本/大负样本池的挖掘
  * same fid 视作 positive，diff fid 视作 negative
  * d_ap = 最“近”的正样本（soft 版可扩展）
  * d_an = 最难负样本（最近的负样本），可并入额外 dn 分支
  * focal 权重 w = (1 - exp(-x/tau))^gamma  （x 默认用 d_ap；也可切到 raw）
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================
# 单 positive 版（基线）
# =========================
class FocalTriplet(nn.Module):
    """
    单 (a,p,n) 的 focal-triplet：
      raw = ReLU( ||a-p|| - ||a-n|| + margin )
      w   = (1 - exp(-x/tau))^gamma,  x 默认为 d_ap（可改为 raw）
      loss = mean( w * raw )
    期望特征已做 L2Norm；支持 squared 欧式距离。
    """
    def __init__(self,
                 margin: float = 0.4,
                 gamma: float = 4.0,
                 tau: float = 0.5,
                 squared: bool = False,
                 detach_weight: bool = True,
                 mode: str = 'pos',
                 eps: float = 1e-9):
        super().__init__()
        assert mode in ('pos', 'raw')
        self.m = float(margin)
        self.g = float(gamma)
        self.tau = float(tau)
        self.squared = bool(squared)
        self.detach_weight = bool(detach_weight)
        self.mode = mode
        self.eps = float(eps)

    def _pair_dist(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.squared:
            # ||x - y||^2
            return (x - y).pow(2).sum(dim=1)
        return (x - y).pow(2).sum(dim=1).add(self.eps).sqrt()

    def forward(self,
                a: torch.Tensor,
                p: torch.Tensor,
                n: torch.Tensor) -> torch.Tensor:
        # a,p,n: (B,D)
        d_ap = self._pair_dist(a, p)
        d_an = self._pair_dist(a, n)

        raw = F.relu(d_ap - d_an + self.m)

        x = d_ap if self.mode == 'pos' else raw
        if self.detach_weight:
            x = x.detach()
        w = (-torch.expm1(-x / self.tau)).clamp_(0.0, 1.0).pow(self.g)  # (1 - e^{-x/tau})^gamma

        return (w * raw).mean()


# =========================
# 批量多 positive 版
# =========================
class BatchFocalTriplet(nn.Module):
    """
    批量多正样本 Triplet（focal 加权）：
      - 输入：a, p ∈ R^{B×D}（通常是同一模态/分支的描述子，已 L2Norm）
              fid ∈ Z^{B}（同 fid 视作 positive，异 fid 视作 negative）
              dn: 可选 ∈ R^{B×D}（额外负样本分支，若提供将纳入最难负计算）
      - 对每个 anchor i：
            d_ap = min_j  dist(a_i, p_j)  over same-fid(j)
            d_an = min_k  dist(a_i, p_k)  over diff-fid(k)   （可与 dn 合并取更小）
            raw  = ReLU(d_ap - d_an + margin)
            w    = (1 - exp(-x/tau))^gamma, x ∈ {d_ap, raw}
      - 返回：mean( w * raw )

    说明：
      * 若 batch 内存在样本 i 只有自己这一个 same-fid 样本，d_ap 也能成立（包含 i 本身）。
      * 若某些 i 在 diff-fid 上无可用负样本（极端小批），d_an 会退化为 +∞，raw=0（被掩蔽）。
    """
    def __init__(self,
                 margin: float = 0.4,
                 gamma: float = 4.0,
                 tau: float = 0.5,
                 squared: bool = False,
                 detach_weight: bool = True,
                 mode: str = 'pos',
                 eps: float = 1e-9):
        super().__init__()
        assert mode in ('pos', 'raw')
        self.m = float(margin)
        self.g = float(gamma)
        self.tau = float(tau)
        self.squared = bool(squared)
        self.detach_weight = bool(detach_weight)
        self.mode = mode
        self.eps = float(eps)

    def _cdist(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.squared:
            # ||x - y||^2 = x^2 + y^2 - 2 x y
            x2 = (x * x).sum(dim=1, keepdim=True)       # (B,1)
            y2 = (y * y).sum(dim=1, keepdim=True).t()   # (1,B)
            m = (x2 + y2 - 2.0 * (x @ y.t())).clamp_min_(0.0)
            return m
        # 欧式距离
        return torch.cdist(x, y, p=2)

    @staticmethod
    def _masked_min(mat: torch.Tensor, mask: torch.Tensor, fill: float = 1e9) -> torch.Tensor:
        # 对每行在 mask=True 的位置取最小值（mask=False 处用 fill 屏蔽）
        masked = torch.where(mask, mat, torch.full_like(mat, fill))
        v, _ = masked.min(dim=1)
        return v

    def forward(self,
                a: torch.Tensor,
                p: torch.Tensor,
                fid: torch.Tensor,
                dn: torch.Tensor | None = None) -> torch.Tensor:
        """
        a, p : (B,D)  — 建议已 L2Norm
        fid  : (B,)   — 同 fid 为正样本、异 fid 为负样本
        dn   : (B,D)  — 可选额外负样本（例如你的 n 分支），若提供会参与最难负
        """
        assert a.ndim == p.ndim == 2 and a.size(0) == p.size(0)
        B = a.size(0)
        assert fid.ndim == 1 and fid.size(0) == B

        # (B,B) 两两距离：anchor=a_i，候选正负来自 p_j
        D = self._cdist(a, p)  # 距离越小越相似

        # 掩码：同 fid 是 positive，异 fid 是 negative
        same = fid.view(-1, 1).eq(fid.view(1, -1))  # (B,B)
        diff = ~same

        # 正样本距离：同 fid 的“最近”距离（包含 i 本身，保证有解）
        d_ap = self._masked_min(D, same, fill=1e9)

        # 负样本距离：异 fid 的“最难负”（最近负样本）；若没有负样本则为 +∞
        d_an = self._masked_min(D, diff, fill=1e9)

        # 结合额外 dn 分支（若提供）：把 a 对 dn 的距离的“最小值”也并进 d_an
        if dn is not None:
            d_an_dn = self._cdist(a, dn).min(dim=1).values
            d_an = torch.minimum(d_an, d_an_dn)

        raw = F.relu(d_ap - d_an + self.m)

        x = d_ap if self.mode == 'pos' else raw
        if self.detach_weight:
            x = x.detach()
        # w ∈ [0,1]，x 越大权重越大；tau 控制曲线陡峭度
        w = (-torch.expm1(-x / self.tau)).clamp_(0.0, 1.0).pow(self.g)

        return (w * raw).mean()
