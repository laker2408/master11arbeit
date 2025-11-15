# blocks3d_2.py
"""基于图像的3D特征提取模块（使用ViT）"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

# 假设这个已经在项目中实现
from .image3d_encoder import Image3DEncoderViT


class Block3D_2(nn.Module):
    """基于图像的3D特征提取块
    
    使用Vision Transformer从2D图像中提取3D相关特征
    不需要点云输入
    """
    
    def __init__(
        self,
        out_dim: int = 256,
        pretrained: bool = True,
        checkpoint_path: Optional[str] = None,
        freeze_layers: int = 8
    ):
        """
        Args:
            out_dim: 输出特征维度
            pretrained: 是否使用预训练权重
            checkpoint_path: 检查点路径
            freeze_layers: 冻结的层数
        """
        super().__init__()
        
        # 基于ViT的3D图像编码器
        self.img3d_net = Image3DEncoderViT(
            out_dim,
            pretrained=pretrained,
            checkpoint_path=checkpoint_path,
            freeze_layers=freeze_layers,
            use_pointcloud_guidance=False  # 不使用点云引导
        )
        self.out_dim = out_dim
    
    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img: 输入图像 (B, 3, H, W)
            
        Returns:
            基于图像的3D特征 (B, out_dim)，已归一化
        """
        # 通过ViT提取3D相关特征
        features = self.img3d_net(img)  # (B, out_dim)
        
        # L2归一化
        return F.normalize(features, dim=1, eps=1e-8)