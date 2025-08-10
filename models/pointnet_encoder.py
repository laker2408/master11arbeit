import torch
import torch.nn as nn
import torch.nn.functional as F

class PointNetPPEncoder(nn.Module):
    def __init__(self, out_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 64), nn.ReLU(True),
            nn.Linear(64, 256), nn.ReLU(True),
            nn.Linear(256, out_dim)
        )

    def forward(self, pts):
        pts = self.net(pts)                  # (B, N, out_dim)
        return F.normalize(pts.mean(dim=1), dim=1)  # (B, out_dim)
