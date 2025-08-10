#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train MultiDescriptor (仅 2D 与 3d_2 分支)
支持多数据集 + Discrete / Continuous / 无 steerer

✔ 兼容旧版 MultiDescriptor.forward(theta=None, power=1, ...)
   —— 不再传 steer_mode 关键字
"""

# ---------- 保持与你旧脚本一致的路径注入 ----------
import sys, math, random, argparse, datetime, time
from pathlib import Path
sys.path += [str(Path(__file__).resolve().parent.parent),
             str(Path(__file__).resolve().parent)]

# ---------- 通用库 ----------
import numpy as np
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

# ---------- 项目内部 ----------
from datasets import TripletDS, NewPatchDataset, HPatchesTripletDS
from models   import MultiDescriptor
from losses   import FocalTriplet


# -------------------------------------------------- CLI
def parse_args():
    pa = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # 多个根目录可用逗号隔开
    pa.add_argument('--triplet_root',   default='',
                    help='TripletDS 根目录，可逗号分隔多个')
    pa.add_argument('--newpatch_root',  default='',
                    help='NewPatchDataset 根目录，可逗号分隔多个')
    pa.add_argument('--hpatches_root',  default='',
                    help='HPatches Triplet 根目录，可逗号分隔多个')

    pa.add_argument('--save',       required=True,
                    help='权重保存路径 (*.pth)')

    # 训练超参
    pa.add_argument('--epochs', type=int, default=100)
    pa.add_argument('--batch',  type=int, default=64)
    pa.add_argument('--lr',     type=float, default=1e-3)
    pa.add_argument('--out',    type=int,   default=256)
    pa.add_argument('--margin', type=float, default=1.2)
    pa.add_argument('--gamma',  type=float, default=3.0)
    pa.add_argument('--num_points', type=int, default=512)

    # steerer
    pa.add_argument('--steerer', choices=['none', 'discrete', 'continuous'],
                    default='none')
    pa.add_argument('--max_power', type=int, default=3,
                    help='仅 discrete 模式生效：离散幂次数随机上限')

    # 运行环境
    pa.add_argument('--device', choices=['cpu', 'cuda'], default=None)
    pa.add_argument('--seed',   type=int, default=42)
    return pa.parse_args()


# -------------------------------------------------- Utils
@torch.no_grad()
def rand_theta(bsz, device):
    """θ ~ U(0,2π) for Continuous-Steerer"""
    return torch.rand(bsz, 1, device=device) * (2 * math.pi)


def split_roots(root_str):
    """把逗号隔开的路径拆成列表并去掉空项"""
    return [p.strip() for p in root_str.split(',') if p.strip()]


# -------------------------------------------------- Train
def train(cfg):
    # reproducibility
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device = torch.device(cfg.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"device={device}  steerer={cfg.steerer}")

    # ---------------- 数据集 ----------------
    tfm_rgb = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
    # 移除单独的灰度transform，统一使用RGB
    # tfm_gray = transforms.Compose([
    #     transforms.Resize((64, 64)),
    #     transforms.RandomHorizontalFlip(),
    #     transforms.ToTensor(),
    #     transforms.Normalize([0.5], [0.5])
    # ])

    datasets = []

    for root in split_roots(cfg.triplet_root):
        datasets.append(TripletDS(root, cfg.num_points, tfm_rgb, intra_obj_neg=False))
    for root in split_roots(cfg.newpatch_root):
        datasets.append(NewPatchDataset(root, cfg.num_points, tfm_rgb))
    for root in split_roots(cfg.hpatches_root):
        # 修改：HPatchesTripletDS 也使用 RGB transform
        datasets.append(HPatchesTripletDS(root, tfm_rgb))

    if not datasets:
        raise RuntimeError("❌ 未提供任何数据集路径！")

    loaders = [
        DataLoader(ds, cfg.batch, shuffle=True, num_workers=4,
                   pin_memory=True, drop_last=True)
        for ds in datasets
    ]

    # ---------------- 模型 ----------------
    use_steerer  = (cfg.steerer != 'none')
    steerer_type = 'discrete' if cfg.steerer == 'discrete' else 'continuous'
    net = MultiDescriptor(
        out_dim            = cfg.out,
        use_steerer        = use_steerer,
        steerer_type       = steerer_type,
        use_self_attention = False          # 不用 attention-steerer
    ).to(device)

    opt  = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=1e-4)
    trip = FocalTriplet(cfg.margin, cfg.gamma)
    best = float('inf')
    branches = ('2d', '3d_2')

    # ---------------- 训练循环 ----------------
    for ep in range(1, cfg.epochs + 1):
        net.train(); total, steps = 0.0, 0
        for loader in loaders:
            for batch in tqdm(loader, desc=f"[Ep{ep}] {loader.dataset.__class__.__name__}", leave=False):
                a, p, n = (x.to(device) for x in batch[:3])

                # HPatches 没点云 → 零填充
                dummy_pc = torch.zeros(a.size(0), cfg.num_points, 3,
                                       device=device, dtype=a.dtype)

                # 设置 theta / power
                power, theta = 1, None
                if cfg.steerer == 'discrete':
                    power = random.randint(1, cfg.max_power)
                elif cfg.steerer == 'continuous':
                    theta = rand_theta(a.size(0), device)

                da = net(a, dummy_pc, theta=theta, power=power)
                dp = net(p, dummy_pc, theta=theta, power=power)
                dn = net(n, dummy_pc, theta=theta, power=power)

                loss = sum(trip(da[b], dp[b], dn[b]) for b in branches) / len(branches)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

                total += loss.item(); steps += 1

        avg = total / steps
        print(f"[Ep{ep}] avg_loss = {avg:.4f}")
        if avg < best:
            best = avg
            torch.save({
                'epoch': ep,
                'avg_loss': avg,
                'state_dict': net.state_dict(),
                'steerer_mode': cfg.steerer,
                'time': datetime.datetime.now().isoformat(timespec='seconds')
            }, cfg.save)
            print("   🔥 new best saved:", cfg.save)

    print(f"✅ Training done.  best={best:.4f}")


# -------------------------------------------------- Main
if __name__ == '__main__':
    cfg = parse_args()
    train(cfg)