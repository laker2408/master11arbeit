import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalTriplet(nn.Module):
    def __init__(self, margin=1.5, gamma=5.0):
        super().__init__()
        self.m = margin
        self.g = gamma

    def forward(self, a, p, n):
        pd = F.pairwise_distance(a, p)
        nd = F.pairwise_distance(a, n)
        raw = torch.clamp(pd - nd + self.m, min=0.)
        w = (1 - torch.exp(-raw)) ** self.g
        return (w * raw).mean()
