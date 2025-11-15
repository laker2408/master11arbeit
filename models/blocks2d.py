# models/block2ds.py
import torch
import torch.nn as nn

class L2Norm(nn.Module):
    def __init__(self, eps=1e-10):
        super().__init__()
        self.eps = eps
    def forward(self, x):
        n = torch.sqrt(torch.sum(x * x, dim=1) + self.eps)  # (B,)
        return x / n.unsqueeze(1)

class HardNet(nn.Module):
    """标准 HardNet（与 HardNet++ 权重完全匹配）"""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32, affine=False), nn.ReLU(),

            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32, affine=False), nn.ReLU(),

            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64, affine=False), nn.ReLU(),

            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64, affine=False), nn.ReLU(),

            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128, affine=False), nn.ReLU(),

            nn.Conv2d(128, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128, affine=False), nn.ReLU(),

            nn.Dropout(0.3),
            nn.Conv2d(128, 128, 8, bias=False),
            nn.BatchNorm2d(128, affine=False),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.orthogonal_(m.weight, gain=0.6)

    def input_norm(self, x):
        B = x.size(0)
        flat = x.view(B, -1)
        mean = flat.mean(dim=1, keepdim=True).view(B,1,1,1)
        std  = flat.std(dim=1, keepdim=True).view(B,1,1,1) + 1e-7
        return (x - mean) / std

    def forward(self, x):
        x = self.input_norm(x)
        x = self.features(x)
        x = x.view(x.size(0), -1)  # (B,128)
        return L2Norm()(x)
