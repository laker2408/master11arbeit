# losses/weights.py
import torch

def difficulty_weights(splits, easy=1.0, medium=0.8, hard=0.6, device=None, dtype=None):
    """
    splits: list[str]（'Easy'/'Medium'/'Hard'）或 list[int]（0/1/2）
    返回: (B,) 的权重向量
    """
    if isinstance(splits, (list, tuple)) and len(splits) > 0 and isinstance(splits[0], str):
        wmap = {"Easy": easy, "Medium": medium, "Hard": hard}
        w_list = [wmap.get(s, easy) for s in splits]
        return torch.tensor(w_list, device=device, dtype=dtype)
    else:
        # 假设 0/1/2 分别对应 Easy/Medium/Hard
        base = torch.tensor([easy, medium, hard], device=device, dtype=dtype)
        idx = torch.as_tensor(splits, device=device)
        idx = idx.clamp_(0, 2)
        return base[idx]
