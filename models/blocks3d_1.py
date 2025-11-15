# blocks3d_1.py
"""3D点云特征提取模块（基于PointNet++）"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

# 假设这个已经在项目中实现
from .pointnet_encoder import PointNetPPEncoder


class Block3D_1(nn.Module):
    """3D点云特征提取块
    
    使用PointNet++编码器处理点云数据
    """
    
    def __init__(self, out_dim: int = 256):
        """
        Args:
            out_dim: 输出特征维度
        """
        super().__init__()
        
        # PointNet++编码器
        self.pc_net = PointNetPPEncoder(out_dim)
        self.out_dim = out_dim
    
    def forward(self, pts: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pts: 输入点云 (B, N, 3) 或 (B, N, C)
            
        Returns:
            3D点云特征 (B, out_dim)，已归一化
        """
        # 通过PointNet++提取特征
        features = self.pc_net(pts)  # (B, out_dim)
        
        # L2归一化
        return F.normalize(features, dim=1, eps=1e-8)