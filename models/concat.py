# concat.py
"""特征拼接模块"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Concatenator(nn.Module):
    """特征拼接器
    
    将两个特征拼接后投影到目标维度
    """
    
    def __init__(self, in_dim: int, out_dim: int):
        """
        Args:
            in_dim: 输入特征总维度（通常是 out_dim * 2）
            out_dim: 输出特征维度
        """
        super().__init__()
        
        # 线性投影层（无偏置）
        self.proj = nn.Linear(in_dim, out_dim, bias=False)
        self.out_dim = out_dim
    
    def forward(self, feat1: torch.Tensor, feat2: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feat1: 第一个特征 (B, dim1)
            feat2: 第二个特征 (B, dim2)
            
        Returns:
            拼接并投影后的特征 (B, out_dim)，已归一化
        """
        # 拼接特征
        combined = torch.cat([feat1, feat2], dim=1)  # (B, dim1+dim2)
        
        # 线性投影
        projected = self.proj(combined)  # (B, out_dim)
        
        # L2归一化
        return F.normalize(projected, dim=1, eps=1e-8)


class ConcatenatorBank(nn.Module):
    """拼接器组
    
    管理多个拼接器，用于不同的特征组合
    """
    
    def __init__(self, out_dim: int = 256):
        """
        Args:
            out_dim: 输出特征维度
        """
        super().__init__()
        
        # 两个拼接器：分别用于 2d+3d_1 和 2d+3d_2
        self.concat1 = Concatenator(out_dim * 2, out_dim)  # 2d + 3d_1
        self.concat2 = Concatenator(out_dim * 2, out_dim)  # 2d + 3d_2
        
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
            拼接结果字典
        """
        results = {}
        
        if d3_1 is not None:
            results['concat_1'] = self.concat1(d2, d3_1)
            
        if d3_2 is not None:
            results['concat_2'] = self.concat2(d2, d3_2)
            
        return results