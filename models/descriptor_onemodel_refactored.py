# descriptor_onemodel_refactored.py
"""重构后的多模态描述符模型"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

# 导入拆分后的模块
from .blocks2d import Block2D
from .blocks3d_1 import Block3D_1
from .blocks3d_2 import Block3D_2
from .fusers import FuserBank
from .concat import ConcatenatorBank
from .steerer import (
    DiscreteSteerer, ContinuousSteerer,
    AttentionSteerer1, AttentionSteerer2, AttentionSteerer3
)

__all__ = ['MultiDescriptor']


# ---------- 初始化工具 ----------
def _orth_init(dim: int) -> torch.Tensor:
    """正交初始化（det > 0）"""
    q, _ = torch.linalg.qr(torch.randn(dim, dim))
    if torch.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def _skew_init(dim: int, normalize_spectral: bool = True) -> torch.Tensor:
    """斜对称初始化（||A||_2 ≈ 1）"""
    b = torch.randn(dim, dim)
    a = 0.5 * (b - b.T)
    if normalize_spectral:
        try:
            s = torch.linalg.matrix_norm(a, 2)
        except Exception:
            s = torch.linalg.svdvals(a)[0]
        a = a / (float(s) + 1e-6)
    return a


class MultiDescriptor(nn.Module):
    """多模态描述符模型（重构版）
    
    整合2D图像、3D点云和基于图像的3D特征
    """
    
    def __init__(
        self,
        out_dim: int = 256,
        pretrained: bool = True,
        *,
        # steerer配置
        use_steerer: bool = False,
        steerer_type: str = 'discrete',
        # 兼容性参数
        enable_3d_complementarity: bool = False,
        patch_friendly_backbone: bool = True,
    ):
        super().__init__()
        
        # ─────────────── 特征提取模块 ───────────────
        self.block2d = Block2D(out_dim, pretrained, patch_friendly_backbone)
        self.block3d_1 = Block3D_1(out_dim)  # 点云
        self.block3d_2 = Block3D_2(out_dim, pretrained)  # 基于图像的3D
        
        # ─────────────── 融合与拼接模块 ───────────────
        self.fusers = FuserBank(out_dim)
        self.concatenators = ConcatenatorBank(out_dim)
        
        # ─────────────── Steerer系统 ───────────────
        self.use_steerer = use_steerer
        self.steerers = None
        self._init_steerers(use_steerer, steerer_type, out_dim)
        
        # 保存配置
        self.enable_3d_complementarity = enable_3d_complementarity
        self._steerer_type = steerer_type
        self.out_dim = out_dim
    
    def _init_steerers(self, use_steerer: bool, steerer_type: str, dim: int):
        """初始化转向器"""
        if not use_steerer:
            return
            
        names = ['2d', '3d_1', '3d_2', 'fused_1', 'fused_2', 'concat_1', 'concat_2']
        self.steerers = nn.ModuleDict()
        
        for name in names:
            if steerer_type == 'discrete':
                G = _orth_init(dim)
                self.steerers[name] = DiscreteSteerer(G)
            elif steerer_type == 'continuous':
                A = _skew_init(dim, normalize_spectral=True)
                self.steerers[name] = ContinuousSteerer(A)
            elif steerer_type == 'attn1':
                self.steerers[name] = AttentionSteerer1(dim, torch.randn(dim, dim))
            elif steerer_type == 'attn2':
                self.steerers[name] = AttentionSteerer2(dim, torch.randn(dim, dim))
            elif steerer_type == 'attn3':
                self.steerers[name] = AttentionSteerer3(dim, torch.randn(dim, dim))
            else:
                raise ValueError(f"Unknown steerer_type: {steerer_type}")
    
    def _apply_steerer(
        self,
        desc: torch.Tensor,
        name: str,
        theta=None,
        power=1,
        use_original_steerer=True
    ) -> torch.Tensor:
        """应用转向器并归一化"""
        # 如果不使用转向器，直接返回
        if not use_original_steerer or not self.use_steerer or self.steerers is None:
            return desc  # 输入已经归一化
            
        s = self.steerers[name]
        out = desc
        
        # 根据转向器类型应用
        if isinstance(s, DiscreteSteerer):
            use = bool(power) if not isinstance(power, torch.Tensor) else bool(torch.any(power != 0))
            if use:
                out = s.steer_descriptions(out, power, normalize=False)
                
        elif isinstance(s, ContinuousSteerer):
            if isinstance(theta, float):
                use = abs(theta) > 1e-8
            elif isinstance(theta, torch.Tensor):
                use = torch.any(~torch.isclose(theta, torch.zeros_like(theta), atol=1e-8, rtol=0.0))
            else:
                use = False
            if use:
                out = s.steer_descriptions(out, theta, normalize=False)
                
        else:  # AttentionSteerer
            out = s(out)
        
        return F.normalize(out, dim=1, eps=1e-8)
    
    def _compute_single_branch(
        self,
        desc_type: str,
        img: torch.Tensor,
        pts: Optional[torch.Tensor],
        theta,
        power,
        use_original_steerer
    ) -> torch.Tensor:
        """计算单个分支的特征"""
        apply = lambda x, name: self._apply_steerer(
            x, name, theta=theta, power=power, use_original_steerer=use_original_steerer
        )
        
        if desc_type == '2d':
            d2 = self.block2d(img)
            return apply(d2, '2d')
            
        elif desc_type == '3d_1':
            if pts is None:
                raise ValueError("desc_type='3d_1' requires pts")
            d3_1 = self.block3d_1(pts)
            return apply(d3_1, '3d_1')
            
        elif desc_type == '3d_2':
            d3_2 = self.block3d_2(img)
            return apply(d3_2, '3d_2')
            
        elif desc_type in ('fused_1', 'concat_1'):
            if pts is None:
                raise ValueError(f"desc_type='{desc_type}' requires pts")
            d2 = self.block2d(img)
            d3_1 = self.block3d_1(pts)
            
            if desc_type == 'fused_1':
                fused = self.fusers.fuser1(d2, d3_1)
                return apply(fused, 'fused_1')
            else:  # concat_1
                concat = self.concatenators.concat1(d2, d3_1)
                return apply(concat, 'concat_1')
                
        elif desc_type in ('fused_2', 'concat_2'):
            d2 = self.block2d(img)
            d3_2 = self.block3d_2(img)
            
            if desc_type == 'fused_2':
                fused = self.fusers.fuser2(d2, d3_2)
                return apply(fused, 'fused_2')
            else:  # concat_2
                concat = self.concatenators.concat2(d2, d3_2)
                return apply(concat, 'concat_2')
                
        else:
            raise ValueError(f"Invalid desc_type '{desc_type}'")
    
    def forward(
        self,
        img: torch.Tensor,
        pts: Optional[torch.Tensor] = None,
        *,
        theta=None,
        power=1,
        use_original_steerer=True,
        desc_type: Optional[str] = None
    ):
        """前向传播
        
        Args:
            img: 输入图像 (B, 3, H, W)
            pts: 输入点云 (B, N, 3)，可选
            theta: 连续转向参数
            power: 离散转向参数
            use_original_steerer: 是否使用转向器
            desc_type: 指定返回的描述符类型，None表示返回所有
            
        Returns:
            如果desc_type指定：返回对应的特征张量
            否则：返回包含所有分支特征的字典
        """
        # 推理模式：只计算指定分支
        if desc_type is not None:
            return self._compute_single_branch(
                desc_type, img, pts, theta, power, use_original_steerer
            )
        
        # 训练模式：计算所有分支
        if pts is None:
            raise ValueError("Training mode requires pts for computing 3d_1 branch")
        
        apply = lambda x, name: self._apply_steerer(
            x, name, theta=theta, power=power, use_original_steerer=use_original_steerer
        )
        
        # 提取基础特征
        d2 = self.block2d(img)
        d3_1 = self.block3d_1(pts)
        d3_2 = self.block3d_2(img)
        
        # 融合特征
        fused = self.fusers(d2, d3_1, d3_2)
        concat = self.concatenators(d2, d3_1, d3_2)
        
        # 应用转向器并返回
        return {
            '2d': apply(d2, '2d'),
            '3d_1': apply(d3_1, '3d_1'),
            '3d_2': apply(d3_2, '3d_2'),
            'fused_1': apply(fused['fused_1'], 'fused_1'),
            'fused_2': apply(fused['fused_2'], 'fused_2'),
            'concat_1': apply(concat['concat_1'], 'concat_1'),
            'concat_2': apply(concat['concat_2'], 'concat_2'),
        }