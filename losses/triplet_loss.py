import torch
import torch.nn as nn
import torch.nn.functional as F

class TripletLoss(nn.Module):
    """
    标准三元组损失：max(0, d(ap) - d(an) + margin)
    - distance: 'euclidean' 或 'cosine'
    - squared:  欧氏距离是否用平方形式（不开方，更稳定，梯度更平滑）
    - 假定输入 shape=[B, D]
    """
    def __init__(self, margin=0.7, distance='euclidean', squared=True, eps=1e-12):
        super().__init__()
        assert distance in ('euclidean', 'cosine')
        self.m = margin
        self.distance = distance
        self.squared = squared
        self.eps = eps

    def _euclidean(self, x, y):
        diff2 = (x - y).pow(2).sum(dim=1)  # [B]
        if self.squared:
            return diff2
        # 避免 sqrt(0) 的梯度问题
        return (diff2 + self.eps).sqrt()

    def _cosine(self, x, y):
        # 若已做过 L2Norm，cosine 更稳：d = 1 - cos
        cos = F.cosine_similarity(x, y, dim=1).clamp(-1.0, 1.0)
        return 1.0 - cos  # [B]

    def forward(self, a, p, n):
        if self.distance == 'euclidean':
            dap = self._euclidean(a, p)
            dan = self._euclidean(a, n)
        else:
            dap = self._cosine(a, p)
            dan = self._cosine(a, n)

        loss = F.relu(dap - dan + self.m)  # [B]
        return loss.mean()
