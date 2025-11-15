# # losses/hardnet_losses.py
# import torch

# def _distance_matrix(anchor, positive):
#     """pairwise 欧氏距离矩阵 (B,B)，输入已 L2 归一化更稳。"""
#     eps = 1e-8
#     # (a - p)^2 = |a|^2 + |p|^2 - 2 a·p
#     a2 = torch.sum(anchor*anchor, dim=1, keepdim=True)
#     p2 = torch.sum(positive*positive, dim=1, keepdim=True)
#     dist2 = a2 + p2.t() - 2.0 * (anchor @ positive.t())
#     dist2 = torch.clamp(dist2, min=0.0)
#     return torch.sqrt(dist2 + eps)

# def loss_HardNet(anchor, positive, anchor_swap=True, anchor_ave=False,
#                  margin=1.0, batch_reduce='min', loss_type='triplet_margin'):
#     """
#     Hardest-in-batch triplet loss（HardNet 核心）
#     anchor, positive: (B,128)
#     """
#     assert anchor.shape == positive.shape and anchor.dim() == 2
#     eps = 1e-8
#     dist = _distance_matrix(anchor, positive) + eps
#     B = dist.size(0)
#     eye = torch.eye(B, device=dist.device)

#     pos = torch.diag(dist)  # 正样本距离

#     # 屏蔽对角线，同时屏蔽过小值（避免同图像重复）
#     dist_off = dist + eye * 10.0
#     mask = ((dist_off >= 0.008).float() - 1.0) * (-1.0)
#     dist_off = dist_off + mask * 10.0

#     if batch_reduce == 'min':
#         min_neg = torch.min(dist_off, dim=1)[0]
#         if anchor_swap:
#             min_neg2 = torch.min(dist_off, dim=0)[0]
#             min_neg = torch.min(min_neg, min_neg2)
#     elif batch_reduce == 'average':
#         min_neg = dist_off.reshape(-1)
#         if anchor_swap:
#             min_neg2 = dist_off.t().reshape(-1)
#             min_neg = torch.min(min_neg, min_neg2)
#         pos = pos.repeat(B)
#     elif batch_reduce == 'random':
#         idx = torch.randperm(B, device=dist.device)
#         min_neg = dist_off.gather(1, idx.view(-1,1)).squeeze(1)
#         if anchor_swap:
#             min_neg2 = dist_off.t().gather(1, idx.view(-1,1)).squeeze(1)
#             min_neg = torch.min(min_neg, min_neg2)
#     else:
#         raise ValueError(f"Unknown batch_reduce: {batch_reduce}")

#     if loss_type == "triplet_margin":
#         loss = torch.clamp(margin + pos - min_neg, min=0.0)
#     elif loss_type == "softmax":
#         exp_pos = torch.exp(2.0 - pos)
#         exp_den = exp_pos + torch.exp(2.0 - min_neg) + eps
#         loss = -torch.log(exp_pos / exp_den)
#     elif loss_type == "contrastive":
#         loss = torch.clamp(margin - min_neg, min=0.0) + pos
#     else:
#         raise ValueError(f"Unknown loss_type: {loss_type}")

#     return loss.mean()
# losses/hardnet_losses.py
import torch
import torch.nn.functional as F

def _distance_matrix(anchor, positive):
    eps = 1e-8
    a2 = torch.sum(anchor*anchor, dim=1, keepdim=True)
    p2 = torch.sum(positive*positive, dim=1, keepdim=True)
    dist2 = a2 + p2.t() - 2.0 * (anchor @ positive.t())
    dist2 = torch.clamp(dist2, min=0.0)
    return torch.sqrt(dist2 + eps)

def loss_HardNet(anchor, positive, anchor_swap=True, anchor_ave=False,
                 margin=1.0, batch_reduce='min', loss_type='triplet_margin',
                 gamma=5.0):
    """
    新增: loss_type='focal_triplet_weighted' —— 将论文的 Focal Triplet 加权
    用于 HardNet 的 hardest-in-batch triplet。gamma 为聚焦因子。
    其余分支保持原样。
    """
    assert anchor.shape == positive.shape and anchor.dim() == 2
    eps = 1e-8
    dist = _distance_matrix(anchor, positive) + eps
    B = dist.size(0)
    eye = torch.eye(B, device=dist.device)

    pos = torch.diag(dist)  # d+

    # 屏蔽对角线与过小值，避免假负样
    dist_off = dist + eye * 10.0
    mask = ((dist_off >= 0.008).float() - 1.0) * (-1.0)
    dist_off = dist_off + mask * 10.0

    # 批内最难负样（可选 average/random，与原实现一致）
    if batch_reduce == 'min':
        min_neg = torch.min(dist_off, dim=1)[0]
        if anchor_swap:
            min_neg2 = torch.min(dist_off, dim=0)[0]
            min_neg = torch.min(min_neg, min_neg2)
    elif batch_reduce == 'average':
        min_neg = dist_off.reshape(-1)
        if anchor_swap:
            min_neg2 = dist_off.t().reshape(-1)
            min_neg = torch.min(min_neg, min_neg2)
        pos = pos.repeat(B)
    elif batch_reduce == 'random':
        idx = torch.randperm(B, device=dist.device)
        min_neg = dist_off.gather(1, idx.view(-1,1)).squeeze(1)
        if anchor_swap:
            min_neg2 = dist_off.t().gather(1, idx.view(-1,1)).squeeze(1)
            min_neg = torch.min(min_neg, min_neg2)
    else:
        raise ValueError(f"Unknown batch_reduce: {batch_reduce}")

    # 标准 triplet
    triplet = torch.clamp(margin + pos - min_neg, min=0.0)

    if loss_type == "triplet_margin":
        return triplet.mean()

    elif loss_type == "softmax":
        exp_pos = torch.exp(2.0 - pos)
        exp_den = exp_pos + torch.exp(2.0 - min_neg) + eps
        return (-torch.log(exp_pos / exp_den)).mean()

    elif loss_type == "contrastive":
        return (torch.clamp(margin - min_neg, min=0.0) + pos).mean()

    elif loss_type == "focal_triplet_weighted":
        # 论文式加权: w = (L / upper(L))^gamma, upper(L) = margin + 2
        upper = margin + 2.0
        # 避免除零：全 0 时令分母为 1，且权重为 0
        norm = (triplet / max(upper, 1e-6)).clamp(min=0.0, max=1.0)
        w = norm.pow(gamma)
        # 按论文思想对样本权重化求平均
        # 等价于 (w * triplet).mean(); 也可用加权平均 sum(w*triplet)/sum(w+eps)
        loss = (w * triplet).mean()
        return loss

    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")
