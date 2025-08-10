#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Rotation-Steerer modules:
  - DiscreteSteerer
  - ContinuousSteerer
  - AttentionSteerer1 / 2 / 3
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------------------------------------------ #
# Discrete + Continuous
# ------------------------------------------------------------------ #
class DiscreteSteerer(nn.Module):
    def __init__(self, generator: torch.Tensor):
        super().__init__()
        q, _ = torch.linalg.qr(generator)
        self.generator = nn.Parameter(q)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.generator)

    def steer_descriptions(self, desc, power: int = 1, normalize: bool = False):
        if power <= 0:
            return desc
        for _ in range(power):
            desc = self.forward(desc)
        return F.normalize(desc, dim=-1) if normalize else desc


# class ContinuousSteerer(nn.Module):
#     def __init__(self, generator: torch.Tensor):
#         super().__init__()
#         A = generator - generator.T
#         self.generator = nn.Parameter(A)

#     def forward(self, x: torch.Tensor, theta: torch.Tensor):
#         return F.linear(x, torch.matrix_exp(theta * self.generator))

#     def steer_descriptions(self, desc, theta, normalize: bool = False):
#         if theta is None:
#             return desc
#         desc = self.forward(desc, theta)
#         return F.normalize(desc, dim=-1) if normalize else desc
import torch
import torch.nn as nn
import torch.nn.functional as F

class ContinuousSteerer(nn.Module):
    """
    连续旋转 Steerer
    generator = A (反对称矩阵，形状 [D, D])，最终旋转矩阵 R = exp(theta * A)
    支持：
      • theta 为标量          → 整个 batch 共用一个 R
      • theta 为 [B] / [B,1] → 每样本独立 R  (批量 matrix_exp)
    """
    def __init__(self, generator: torch.Tensor):
        super().__init__()
        A = generator - generator.T                # 反对称化
        self.generator = nn.Parameter(A)          # 可训练参数

    def _batch_matrix_exp(self, theta: torch.Tensor) -> torch.Tensor:
        """
        theta : [B] 或 [B,1]
        return: [B, D, D]  (批量旋转矩阵)
        """
        B = theta.numel()
        A = self.generator.unsqueeze(0).expand(B, -1, -1)      # [B,D,D]
        R = torch.matrix_exp(theta.view(B, 1, 1) * A)          # [B,D,D]
        return R

    def forward(self, x: torch.Tensor, theta: torch.Tensor):
        """
        x     : [B, D]  描述子
        theta : scalar  or  [B] / [B,1]  弧度
        out   : [B, D]  旋转后描述子
        """
        if theta is None:
            return x  # 不旋转

        if theta.dim() == 0:                     # 标量 θ → 共用一张 R
            R = torch.matrix_exp(theta * self.generator)       # [D,D]
            return F.linear(x, R)                               # [B,D]
        else:                                      # 批量 θ
            R = self._batch_matrix_exp(theta)                   # [B,D,D]
            return torch.bmm(x.unsqueeze(1), R).squeeze(1)      # [B,D]

    # 保持原 API：steer_descriptions(desc, theta, normalize=True)
    def steer_descriptions(self, desc, theta, normalize: bool = False):
        if theta is None:
            return desc
        desc = self.forward(desc, theta)
        return F.normalize(desc, dim=-1) if normalize else desc


# ------------------------------------------------------------------ #
# Attention Steerers
# ------------------------------------------------------------------ #
# -- Attn 1 --------------------------------------------------------- #
class AttentionSteerer1(nn.Module):
    def __init__(self, dim: int, generator: torch.Tensor):
        super().__init__()
        self.dim = dim
        self.inter_channel = dim
        q, _ = torch.linalg.qr(generator)

        self.register_buffer('q', q)
        self.generator = nn.Parameter(q)

        self.conv1 = nn.Conv1d(dim, self.inter_channel, 1)
        self.conv2 = nn.Conv1d(dim, self.inter_channel, 1)
        self.conv3 = nn.Conv1d(self.inter_channel, self.inter_channel, 1)

    def forward(self, x: torch.Tensor):
        if x.dim() != 3:
            x = x.unsqueeze(-1)

        x1, x2 = self.conv1(x), self.conv2(x)
        x_diff = x1 - x2.permute(0, 2, 1)
        convariance = self.conv3(x_diff)

        R, _ = torch.linalg.qr(convariance)
        gen_rotated = torch.matmul(self.generator.unsqueeze(0), R)

        x_flat = x.squeeze(-1)
        out = torch.bmm(x_flat.unsqueeze(1), gen_rotated.transpose(1, 2)).squeeze(1)
        return out

    def steer_descriptions(self, desc, power: int = 1, normalize: bool = False):
        if power <= 0:
            return desc
        for _ in range(power):
            desc = self.forward(desc)
        return F.normalize(desc, dim=-1) if normalize else desc


# -- Attn 2 --------------------------------------------------------- #
class AttentionSteerer2(nn.Module):
    def __init__(self, dim: int, generator: torch.Tensor, factor: int = 1):
        super().__init__()
        self.dim = dim
        self.inter_channel = max(dim // factor, 4)

        q, _ = torch.linalg.qr(generator)
        self.register_buffer('init_generator', q)
        self.generator = nn.Parameter(q.clone())

        self.conv1 = nn.Conv1d(dim, self.inter_channel, 1)
        self.conv2 = nn.Conv1d(dim, self.inter_channel, 1)
        self.bn1 = nn.BatchNorm1d(self.inter_channel)
        self.bn2 = nn.BatchNorm1d(self.inter_channel)

        self.attention = nn.Sequential(
            nn.Conv1d(self.inter_channel, self.inter_channel, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(self.inter_channel, self.inter_channel, 1)
        )
        self.proj = nn.Linear(self.inter_channel, dim, bias=False)

    def forward(self, x: torch.Tensor):
        if x.dim() == 2:
            x = x.unsqueeze(-1)

        bs = x.size(0)
        x1 = self.bn1(self.conv1(x)).squeeze(-1)
        x2 = self.bn2(self.conv2(x)).squeeze(-1)

        attn = torch.softmax(x1 * x2, dim=-1)
        attn = self.attention(attn.unsqueeze(-1)).squeeze(-1)

        R = self.proj(attn).view(bs, self.dim, 1)
        gen_rotated = self.generator.unsqueeze(0) + R
        q, _ = torch.linalg.qr(gen_rotated)

        x_flat = x.squeeze(-1)
        out = torch.bmm(x_flat.unsqueeze(1), q.transpose(1, 2)).squeeze(1)
        return out


# -- Attn 3  (⚠️ 已修复多 GPU lazy-wrapper bug) ----------------------- #
class AttentionSteerer3(nn.Module):
    def __init__(self, dim: int, generator: torch.Tensor, factor: int = 1):
        super().__init__()
        self.dim = dim
        self.inter_channel = max(dim // factor, 4)

        q, _ = torch.linalg.qr(generator)
        self.generator = nn.Parameter(q)

        self.conv1 = nn.Conv1d(dim, self.inter_channel, 1)
        self.conv2 = nn.Conv1d(dim, self.inter_channel, 1)
        self.bn1 = nn.BatchNorm1d(self.inter_channel)
        self.bn2 = nn.BatchNorm1d(self.inter_channel)

        self.attention = nn.Sequential(
            nn.Conv1d(self.inter_channel, self.inter_channel, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(self.inter_channel, self.inter_channel, 1)
        )
        self.proj = nn.Linear(self.inter_channel, dim, bias=False)
        self.alpha = nn.Parameter(torch.tensor(0.1))

        # ✅ 只创建一次单位阵，避免 DataParallel lazy-wrapper 冲突
        self.register_buffer('I', torch.eye(dim).unsqueeze(0))

    def forward(self, x: torch.Tensor):
        if x.dim() == 2:
            x = x.unsqueeze(-1)

        bs = x.size(0)
        x1 = self.bn1(self.conv1(x)).squeeze(-1)
        x2 = self.bn2(self.conv2(x)).squeeze(-1)

        attn = torch.softmax(x1 * x2, dim=-1)
        attn = self.attention(attn.unsqueeze(-1)).squeeze(-1)

        rotation_update = self.proj(attn)
        skew = self.alpha * (rotation_update.unsqueeze(1) - rotation_update.unsqueeze(2))

        # ✅ 使用预注册 buffer，防止多 GPU 重复 wrap
        I = self.I.to(x.device)
        R = torch.linalg.solve(I + skew / 2, I - skew / 2)

        gen_rotated = torch.matmul(self.generator.unsqueeze(0), R)
        x_flat = x.squeeze(-1)
        out = torch.bmm(x_flat.unsqueeze(1), gen_rotated.transpose(1, 2)).squeeze(1)
        return out


# ------------------------------------------------------------------ #
if __name__ == '__main__':
    bs, dim = 4, 512
    desc = torch.randn(bs, dim)
    G = torch.randn(dim, dim)
    model = AttentionSteerer3(dim, G).cuda()
    out = model(desc.cuda())
    print(out.shape)
