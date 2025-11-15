# -*- coding: utf-8 -*-
# /home/chen/projects/master/datasets/aug_noise.py
from typing import Optional, Dict, Any, Callable
import math
import torch
import torch.nn.functional as F
from torchvision import transforms

# --------- 工具 ---------
def _rand_bool(p: float) -> bool:
    return torch.rand(1).item() < float(p)

def _clamp_img01(x: torch.Tensor) -> torch.Tensor:
    # 假定 x 已是标准化后的张量时，不做 clamp；若你在加噪声前未做归一化，可改为 clamp 到 [0,1]
    return x

# --------- 图像噪声（作用于 NCHW 或 CHW） ---------
def make_img_noise(cfg: Optional[Dict[str, Any]]) -> Optional[Callable[[torch.Tensor], torch.Tensor]]:
    """
    返回一个可调用对象：img_t -> img_t
    传入 None 则返回 None（不加噪声）
    cfg 示例：
    {
      "gaussian": {"p":0.5, "std":0.03},
      "speckle":  {"p":0.2, "std":0.02},
      "saltpepper":{"p":0.2, "amount":0.01},
      "cutout":   {"p":0.3, "num":1, "max_frac":0.25},
      "blur":     {"p":0.2, "ksize":3},
      "color_jitter": {"p":0.3, "brightness":0.2, "contrast":0.2, "saturation":0.2, "hue":0.05},
    }
    """
    if not cfg:
        return None

    # 预建 torchvision 的颜色抖动
    cj_tf = None
    if "color_jitter" in cfg:
        cj = cfg["color_jitter"]
        cj_tf = transforms.ColorJitter(
            brightness=float(cj.get("brightness", 0.0)),
            contrast=float(cj.get("contrast", 0.0)),
            saturation=float(cj.get("saturation", 0.0)),
            hue=float(cj.get("hue", 0.0)),
        )
        cj_p = float(cj.get("p", 0.0))
    else:
        cj_p = 0.0

    def _apply(img: torch.Tensor) -> torch.Tensor:
        # 支持 CHW 或 NCHW；如果是 NCHW 会逐张处理
        if img.dim() == 3:
            imgs = [img]
            batch = False
        elif img.dim() == 4:
            imgs = list(img)  # 拆成每张 CHW
            batch = True
        else:
            return img

        out = []
        for im in imgs:
            x = im

            # 可选：把 ImageNet 归一化前置于噪声之后；若你当前 _img64_tensor 已做 Normalize，
            # 建议把 _img64_tensor 的 Normalize 移到“噪声之后”更合理（见下面 Dataset 改动示例）
            # 这里默认 x 已经是 normalize 后的张量，就不做 clamp

            # 1) 高斯噪声 (加性)
            if "gaussian" in cfg and _rand_bool(cfg["gaussian"].get("p", 0.0)):
                std = float(cfg["gaussian"].get("std", 0.03))
                x = x + torch.randn_like(x) * std

            # 2) 乘性斑点噪声（speckle）
            if "speckle" in cfg and _rand_bool(cfg["speckle"].get("p", 0.0)):
                std = float(cfg["speckle"].get("std", 0.02))
                x = x * (1.0 + torch.randn_like(x) * std)

            # 3) 椒盐噪声
            if "saltpepper" in cfg and _rand_bool(cfg["saltpepper"].get("p", 0.0)):
                amount = float(cfg["saltpepper"].get("amount", 0.01))
                c, h, w = x.shape
                num = int(h * w * amount)
                if num > 0:
                    idx = torch.randint(0, h*w, (num,), device=x.device)
                    # 随机一半盐、一半椒
                    half = num // 2
                    mask = torch.zeros(h*w, device=x.device)
                    mask[idx] = 1.0
                    mask = mask.view(1, 1, h, w)
                    salt = (torch.rand_like(mask) > 0.5).float()
                    pepper = 1.0 - salt
                    x = x * (1.0 - mask) + mask * (salt*1.0 + pepper*0.0)

            # 4) Cutout / 随机遮挡
            if "cutout" in cfg and _rand_bool(cfg["cutout"].get("p", 0.0)):
                num = int(cfg["cutout"].get("num", 1))
                max_frac = float(cfg["cutout"].get("max_frac", 0.25))
                c, h, w = x.shape
                for _ in range(max(1, num)):
                    ch = int(h * max_frac * torch.rand(1).item())
                    cw = int(w * max_frac * torch.rand(1).item())
                    if ch < 1 or cw < 1:
                        continue
                    cy = torch.randint(0, h - ch + 1, (1,)).item()
                    cx = torch.randint(0, w - cw + 1, (1,)).item()
                    x[:, cy:cy+ch, cx:cx+cw] = 0.0

            # 5) 轻度模糊（方框卷积近似）
            if "blur" in cfg and _rand_bool(cfg["blur"].get("p", 0.0)):
                k = int(cfg["blur"].get("ksize", 3))
                if k % 2 == 1 and k > 1:
                    pad = k // 2
                    # 逐通道 2D 平滑
                    x = x.unsqueeze(0)  # NCHW
                    weight = torch.ones(1, 1, k, k, device=x.device) / (k * k)
                    x = F.conv2d(x, weight.expand(3, 1, k, k), padding=pad, groups=3)
                    x = x.squeeze(0)

            # 6) 颜色抖动（在张量域调用）
            if cj_tf is not None and _rand_bool(cj_p):
                # ColorJitter 期待 PIL 或 FloatTensor [0,1]，此处直接用 tensor 版本
                x = cj_tf(x)

            out.append(_clamp_img01(x))

        if batch:
            return torch.stack(out, dim=0)
        else:
            return out[0]

    return _apply

# --------- 点云噪声（作用于 (N,3) ） ---------
def make_pc_noise(cfg: Optional[Dict[str, Any]]) -> Optional[Callable[[torch.Tensor], torch.Tensor]]:
    """
    cfg 示例：
    {
      "jitter": {"p":0.7, "sigma":0.005, "clip":0.02},
      "dropout":{"p":0.3, "ratio":0.05},
      "small_rotate":{"p":0.3, "deg":5.0},   # 3D 小旋转（各轴独立均匀）
      "scaling":{"p":0.2, "min":0.95, "max":1.05}
    }
    """
    if not cfg:
        return None

    def _apply(pts: torch.Tensor) -> torch.Tensor:
        x = pts
        if x.ndim != 2 or x.shape[1] != 3:
            return x

        # 1) 随机抖动
        if "jitter" in cfg and _rand_bool(cfg["jitter"].get("p", 0.0)):
            sigma = float(cfg["jitter"].get("sigma", 0.005))
            clip  = float(cfg["jitter"].get("clip", 0.02))
            noise = torch.clamp(torch.randn_like(x) * sigma, -clip, clip)
            x = x + noise

        # 2) 点丢弃
        if "dropout" in cfg and _rand_bool(cfg["dropout"].get("p", 0.0)):
            ratio = float(cfg["dropout"].get("ratio", 0.05))
            n = x.shape[0]
            m = int(n * ratio)
            if m > 0:
                keep = torch.ones(n, dtype=torch.bool, device=x.device)
                drop_idx = torch.randperm(n, device=x.device)[:m]
                keep[drop_idx] = False
                # 简单做法：把被丢弃的点复制一些保留点，保证固定 N
                if keep.sum() > 0:
                    kept = x[keep]
                    rep = (n - kept.shape[0])
                    if rep > 0:
                        pad = kept[torch.randint(0, kept.shape[0], (rep,), device=x.device)]
                        x = torch.cat([kept, pad], dim=0)
                # 若 keep 全 False，退化为不做丢弃

        # 3) 小旋转
        if "small_rotate" in cfg and _rand_bool(cfg["small_rotate"].get("p", 0.0)):
            deg = float(cfg["small_rotate"].get("deg", 5.0))
            rad = math.radians(deg)
            ax = (torch.rand(3) * 2 - 1) * rad  # [-rad, rad]
            cx, sx = torch.cos(ax[0]), torch.sin(ax[0])
            cy, sy = torch.cos(ax[1]), torch.sin(ax[1])
            cz, sz = torch.cos(ax[2]), torch.sin(ax[2])
            Rx = torch.tensor([[1,0,0],[0,cx,-sx],[0,sx,cx]], dtype=x.dtype, device=x.device)
            Ry = torch.tensor([[cy,0,sy],[0,1,0],[-sy,0,cy]], dtype=x.dtype, device=x.device)
            Rz = torch.tensor([[cz,-sz,0],[sz,cz,0],[0,0,1]], dtype=x.dtype, device=x.device)
            R  = Rz @ Ry @ Rx
            x = x @ R.T

        # 4) 缩放
        if "scaling" in cfg and _rand_bool(cfg["scaling"].get("p", 0.0)):
            smin = float(cfg["scaling"].get("min", 0.95))
            smax = float(cfg["scaling"].get("max", 1.05))
            s = torch.empty(1, device=x.device).uniform_(smin, smax).item()
            x = x * s

        return x

    return _apply
