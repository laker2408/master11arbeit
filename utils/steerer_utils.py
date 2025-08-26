# utils/steerer_utils.py
import torch
from models.steerer import DiscreteSteerer, ContinuousSteerer

@torch.no_grad()
def project_steerers(net):
    """
    将 steerer 的生成矩阵投影回“几何安全集合”：
      - DiscreteSteerer: generator -> 正交矩阵 (QR)
      - ContinuousSteerer: generator -> 斜对称 (A = (A - A^T)/2)
    兼容单/多卡：m = getattr(net, "module", net)
    """
    m = getattr(net, "module", net)
    if not hasattr(m, 'steerers') or m.steerers is None:
        return
    for s in m.steerers.values():
        if isinstance(s, DiscreteSteerer):
            q, _ = torch.linalg.qr(s.generator.data)
            # 保证 det>0（可选）
            if torch.linalg.det(q) < 0:
                q[:, 0] *= -1
            s.generator.data.copy_(q)
        elif isinstance(s, ContinuousSteerer):
            A = s.generator.data
            s.generator.data.copy_(0.5 * (A - A.T))
