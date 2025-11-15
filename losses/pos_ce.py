# losses/pos_ce.py
import torch
import torch.nn.functional as F
from .weights import difficulty_weights

def positive_info_nce(z_a: torch.Tensor,
                      z_p: torch.Tensor,
                      splits,
                      temperature: float = 0.07,
                      symmetric: bool = True) -> torch.Tensor:
    """
    z_a, z_p: (B, D) 描述子（建议已做 L2 归一化）
    splits:   list[str] 或 list[int]（'Easy'/'Medium'/'Hard' 或 0/1/2）
    返回: 标量 loss（按难度加权的 InfoNCE）
    """
    # 保险起见再归一化一次（不想重复可删）
    za = F.normalize(z_a, dim=1)
    zp = F.normalize(z_p, dim=1)

    B = za.size(0)
    assert B >= 2, "InfoNCE 需要 batch_size >= 2"

    labels = torch.arange(B, device=za.device)

    # a -> p
    logits_ap = (za @ zp.t()) / temperature  # (B,B)
    ce_ap = F.cross_entropy(logits_ap, labels, reduction="none")  # (B,)

    if symmetric:
        # p -> a
        logits_pa = (zp @ za.t()) / temperature
        ce_pa = F.cross_entropy(logits_pa, labels, reduction="none")
        ce = 0.5 * (ce_ap + ce_pa)  # (B,)
    else:
        ce = ce_ap

    w = difficulty_weights(splits, device=ce.device, dtype=ce.dtype)  # (B,)
    return (ce * w).mean()
