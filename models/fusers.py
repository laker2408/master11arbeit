# fusers.py
"""特征融合模块"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Fuser(nn.Module):
    """通用特征融合器
    
    将两个特征向量融合成一个
    """
    
    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 512):
        """
        Args:
            in_dim: 输入特征总维度（通常是 out_dim * 2）
            out_dim: 输出特征维度
            hidden_dim: 隐藏层维度
        """
        super().__init__()
        
        self.fuser = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(True),
            nn.Linear(hidden_dim, out_dim)
        )
        self.out_dim = out_dim
    
    def forward(self, feat1: torch.Tensor, feat2: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat1: 第一个特征 (B, dim1)
            feat2: 第二个特征 (B, dim2)
            
        Returns:
            融合后的特征 (B, out_dim)，已归一化
        """
        # 拼接特征
        combined = torch.cat([feat1, feat2], dim=1)  # (B, dim1+dim2)
        
        # 通过MLP融合
        fused = self.fuser(combined)  # (B, out_dim)
        
        # L2归一化
        return F.normalize(fused, dim=1, eps=1e-8)


class FuserBank(nn.Module):
    """融合器组
    
    管理多个融合器，用于不同的特征组合
    """
    
    def __init__(self, out_dim: int = 256):
        """
        Args:
            out_dim: 输出特征维度
        """
        super().__init__()
        
        # 两个融合器：分别用于 2d+3d_1 和 2d+3d_2
        self.fuser1 = Fuser(out_dim * 2, out_dim)  # 2d + 3d_1
        self.fuser2 = Fuser(out_dim * 2, out_dim)  # 2d + 3d_2
        
    def forward(
        self,
        d2: torch.Tensor,
        d3_1: torch.Tensor = None,
        d3_2: torch.Tensor = None
    ) -> dict:
        """
        Args:
            d2: 2D特征 (B, out_dim)
            d3_1: 3D点云特征 (B, out_dim)，可选
            d3_2: 基于图像的3D特征 (B, out_dim)，可选
            
        Returns:
            融合结果字典
        """
        results = {}
        
        if d3_1 is not None:
            results['fused_1'] = self.fuser1(d2, d3_1)
            
        if d3_2 is not None:
            results['fused_2'] = self.fuser2(d2, d3_2)
            
        return results