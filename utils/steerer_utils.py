import torch
from models.steerer import DiscreteSteerer, ContinuousSteerer

def project_steerers(net):
    """投影 steerer 生成器回到正交 / 反对称集合"""
    if not hasattr(net.module, 'steerers') or net.module.steerers is None:
        return
    for s in net.module.steerers.values():
        with torch.no_grad():
            if isinstance(s, DiscreteSteerer):
                q, _ = torch.linalg.qr(s.generator.data)
                s.generator.data.copy_(q)
            elif isinstance(s, ContinuousSteerer):
                A = s.generator.data
                s.generator.data.copy_(0.5 * (A - A.T))
