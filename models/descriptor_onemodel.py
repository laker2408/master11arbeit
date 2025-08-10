#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-modal local descriptor network with enhanced 3d_1 and 3d_2 complementarity
— 已添加 `desc_type` 以便推理时只输出单一路径特征
"""
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights
from typing import Optional


# ---------- 自家模块 ----------
from .pointnet_encoder import PointNetPPEncoder
from .image3d_encoder  import Image3DEncoderViT  # 使用增强版本
from .steerer          import (
    DiscreteSteerer, ContinuousSteerer,
    AttentionSteerer1, AttentionSteerer2, AttentionSteerer3
)

__all__ = ['MultiDescriptor']


class MultiDescriptor(nn.Module):
    def __init__(
        self,
        out_dim=256,
        pretrained=True,
        *,
        # --- 旧／旋转类 steerer ---
        use_steerer=False,
        steerer_type='discrete',            # discrete | continuous | attn1/2/3
        # --- Self-Attention steerer ---
        use_self_attention=False,
        self_attention_steerer=None,
        # --- 3D 互补选项 ---
        enable_3d_complementarity=True
    ):
        super().__init__()

        # ─────────────── 2D CNN backbone ───────────────
        res = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.backbone = nn.Sequential(*list(res.children())[:-2])
        self.pool     = nn.AdaptiveAvgPool2d(1)
        self.fc2d     = nn.Sequential(
            nn.Linear(512, 512), nn.ReLU(True), nn.Linear(512, out_dim)
        )

        # ─────────────── 3D 分支 ───────────────
        self.pc_net   = PointNetPPEncoder(out_dim)

        # 增强版 Image3D 编码器
        self.img3d_net = Image3DEncoderViT(
            out_dim,
            pretrained=True,
            checkpoint_path=None,
            freeze_layers=8,
            use_pointcloud_guidance=enable_3d_complementarity
        )
        self.enable_3d_complementarity = enable_3d_complementarity

        # ─────────────── fuser / concat 层 ───────────────
        self.fuser1 = nn.Sequential(nn.Linear(out_dim*2, 512),
                                    nn.ReLU(True), nn.Linear(512, out_dim))
        self.fuser2 = nn.Sequential(nn.Linear(out_dim*2, 512),
                                    nn.ReLU(True), nn.Linear(512, out_dim))

        names = ['2d', '3d_1', '3d_2', 'fused_1', 'fused_2', 'concat_1', 'concat_2']

        # ─────────────── Rotation Steerer 系统 ───────────────
        self.use_steerer = use_steerer
        self.steerers    = None
        if use_steerer:
            self.steerers = nn.ModuleDict()
            for n in names:
                dim = out_dim * 2 if 'concat' in n else out_dim
                G   = torch.randn(dim, dim)
                if steerer_type == 'discrete':
                    self.steerers[n] = DiscreteSteerer(G)
                elif steerer_type == 'continuous':
                    self.steerers[n] = ContinuousSteerer(G)
                elif steerer_type == 'attn1':
                    self.steerers[n] = AttentionSteerer1(dim, G)
                elif steerer_type == 'attn2':
                    self.steerers[n] = AttentionSteerer2(dim, G)
                elif steerer_type == 'attn3':
                    self.steerers[n] = AttentionSteerer3(dim, G)
                else:
                    raise ValueError(f"Unknown steerer_type: {steerer_type}")

        # ─────────────── Self-Attention Steerer 系统 ───────────────
        self.use_self_attention      = use_self_attention
        self.self_attention_steerers = None
        if use_self_attention and self_attention_steerer is not None:
            self.self_attention_steerers = nn.ModuleDict({
                n: self_attention_steerer(out_dim * 2 if 'concat' in n else out_dim)
                for n in names
            })

    # ---------------- 内部工具 ----------------
    def _apply_steerer(self, desc, name, theta=None, power=1):
        """同时支持旧 rotation steerer 与 self-attention steerer"""
        # ① rotation-based
        if self.use_steerer and self.steerers is not None:
            s = self.steerers[name]
            if isinstance(s, DiscreteSteerer):      # 按次方
                if power and power > 0:
                    desc = s.steer_descriptions(desc, power, normalize=True)
            elif isinstance(s, ContinuousSteerer):  # 连续角度
                if theta is not None:
                    desc = s.steer_descriptions(desc, theta, normalize=True)
            else:                                   # AttentionSteerer1/2/3
                desc = s(desc)

        # ② self-attention steerer
        if self.use_self_attention and self.self_attention_steerers is not None:
            desc = self.self_attention_steerers[name](desc)
            desc = F.normalize(desc, dim=1)

        return desc

    def _apply_self_attention_only(self, desc, name):
        if self.use_self_attention and self.self_attention_steerers is not None:
            desc = self.self_attention_steerers[name](desc)
            desc = F.normalize(desc, dim=1)
        return desc

    # ---------------- forward ----------------
    def forward(
        self, img, pts,
        *, theta=None, power=1,
        use_original_steerer=True,
        desc_type: Optional[str] = None
       # ←★ 新增：推理时只输出单一路径
    ):
        # ---- 单模态特征 ----
        d2   = F.normalize(self.fc2d(self.pool(self.backbone(img)).flatten(1)), dim=1)
        d3_1 = self.pc_net(pts)

        d3_2 = (self.img3d_net(img, pointcloud_features=d3_1)
                if self.enable_3d_complementarity else self.img3d_net(img))

        # ---- 融合 / 拼接 ----
        fused_1  = F.normalize(self.fuser1(torch.cat([d2, d3_1], dim=1)), dim=1)
        fused_2  = F.normalize(self.fuser2(torch.cat([d2, d3_2], dim=1)), dim=1)
        concat_1 = F.normalize(torch.cat([d2, d3_1], dim=1), dim=1)
        concat_2 = F.normalize(torch.cat([d2, d3_2], dim=1), dim=1)

        # 选择使用的 steerer 系统
        apply = self._apply_steerer if use_original_steerer else self._apply_self_attention_only

        all_desc = {
            '2d':       apply(d2,        '2d',       theta, power),
            '3d_1':     apply(d3_1,      '3d_1',     theta, power),
            '3d_2':     apply(d3_2,      '3d_2',     theta, power),
            'fused_1':  apply(fused_1,   'fused_1',  theta, power),
            'fused_2':  apply(fused_2,   'fused_2',  theta, power),
            'concat_1': apply(concat_1,  'concat_1', theta, power),
            'concat_2': apply(concat_2,  'concat_2', theta, power),
        }

        # ---- 推理场景：只返回指定分支 ----
        if desc_type is not None:
            if desc_type not in all_desc:
                raise ValueError(f"Invalid desc_type '{desc_type}'. "
                                 f"Choices: {list(all_desc.keys())}")
            return all_desc[desc_type]          # ←★ 返回单个 [B,256] 张量

        # ---- 训练场景：返回全部 ----
        return all_desc
