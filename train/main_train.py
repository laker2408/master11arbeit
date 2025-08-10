import sys
from pathlib import Path
# 将项目根目录加入 sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import os, random, argparse, datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

# --- 项目模块导入 ---
from datasets import TripletDS, NewPatchDataset, HPatchesTripletDS
from models import MultiDescriptor
from losses import FocalTriplet
from utils import project_steerers

# ---------------------- Train 函数 ----------------------
def train(cfg):
    device = torch.device(cfg.device or ('cuda' if torch.cuda.is_available() else 'cpu'))

    tfm_rgb = transforms.Compose([
        transforms.RandomResizedCrop(cfg.crop, (0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.1, 0.1, 0.1, 0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3)
    ])
    tfm_gray = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])

    ds_triplet  = TripletDS(cfg.patch_root, cfg.num_points, tfm_rgb, cfg.intra_obj_neg)
    ds_hpatches = HPatchesTripletDS(cfg.hpatches_root, tfm_gray)
    ds_newpatch = NewPatchDataset(cfg.newpatch_root, cfg.num_points, tfm_rgb)

    dl_triplet  = DataLoader(ds_triplet, cfg.batch, shuffle=True, num_workers=4, pin_memory=True)
    dl_hpatches = DataLoader(ds_hpatches, cfg.batch, shuffle=True, num_workers=4, pin_memory=True)
    dl_newpatch = DataLoader(ds_newpatch, cfg.batch, shuffle=True, num_workers=4, pin_memory=True)

    net = nn.DataParallel(
        MultiDescriptor(cfg.out,
                        use_steerer=cfg.use_steerer,
                        steerer_type=cfg.steerer_type).to(device)
    )

    tri_loss = FocalTriplet(cfg.margin, cfg.gamma)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler()
    best = float('inf')
    desc_types = cfg.desc_types.split(',')
    print("Training descriptor types:", desc_types)

    def backward_update(loss):
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if cfg.use_steerer:
            project_steerers(net)

    for ep in range(1, cfg.epochs + 1):
        net.train()
        total = 0

        # 1) TripletDS
        for batch in tqdm(dl_triplet, desc=f"[Ep{ep}] TripletDS"):
            a, p, n, ap, pp, np_, *_ = [x.to(device) if torch.is_tensor(x) else x for x in batch]
            opt.zero_grad()
            with torch.cuda.amp.autocast():
                theta, power = (torch.empty(1).uniform_(-np.pi, np.pi).item(), 0) \
                    if (cfg.use_steerer and cfg.steerer_type == 'continuous') \
                    else (None, random.randint(1, cfg.max_steerer_power) if cfg.use_steerer else 0)

                desc_a = net(a, ap, theta, power)
                desc_p = net(p, pp, None, 0)
                desc_n = net(n, np_, None, 0)
                loss = sum(tri_loss(desc_a[t], desc_p[t], desc_n[t]) for t in desc_types) / len(desc_types)
            backward_update(loss)
            total += loss.item()

        # 2) HPatches
        valid2d = [t for t in desc_types if ('2d' in t or 'fused' in t or 'concat' in t)]
        if valid2d:
            for a, p, n in tqdm(dl_hpatches, desc=f"[Ep{ep}] HPatches"):
                a, p, n = [x.to(device) for x in (a, p, n)]
                a, p, n = a.repeat(1, 3, 1, 1), p.repeat(1, 3, 1, 1), n.repeat(1, 3, 1, 1)
                dummy_pc = torch.zeros(a.size(0), cfg.num_points, 3, device=device)
                opt.zero_grad()
                with torch.cuda.amp.autocast():
                    da = net(a, dummy_pc)
                    dp = net(p, dummy_pc)
                    dn = net(n, dummy_pc)
                    loss = sum(tri_loss(da[t], dp[t], dn[t]) for t in valid2d) / len(valid2d)
                backward_update(loss)
                total += loss.item()

        # 3) NewPatchDataset
        for batch in tqdm(dl_newpatch, desc=f"[Ep{ep}] NewPatch"):
            a, p, n, ap, pp, np_, *_ = [x.to(device) if torch.is_tensor(x) else x for x in batch]
            opt.zero_grad()
            with torch.cuda.amp.autocast():
                theta, power = (torch.empty(1).uniform_(-np.pi, np.pi).item(), 0) \
                    if (cfg.use_steerer and cfg.steerer_type == 'continuous') \
                    else (None, random.randint(1, cfg.max_steerer_power) if cfg.use_steerer else 0)

                da = net(a, ap, theta, power)
                dp = net(p, pp, None, 0)
                dn = net(n, np_, None, 0)
                loss = sum(tri_loss(da[t], dp[t], dn[t]) for t in desc_types) / len(desc_types)
            backward_update(loss)
            total += loss.item()

        avg = total / (len(dl_triplet) + len(dl_newpatch) + (len(dl_hpatches) if valid2d else 0))
        print(f"[Ep{ep}] avg_loss = {avg:.4f}")
        if avg < best:
            best = avg
            torch.save({
                'epoch': ep,
                'avg_loss': avg,
                'state_dict': net.state_dict(),
                'descriptor_types': desc_types,
                'time': datetime.datetime.now().strftime('%Y-%m-%d_%H:%M:%S')
            }, cfg.save)
            print(" ↳ best model saved")

# ---------------------- CLI 参数 ----------------------
def parse_args():
    pa = argparse.ArgumentParser()
    pa.add_argument('--patch_root', required=True)
    pa.add_argument('--hpatches_root', required=True)
    pa.add_argument('--newpatch_root', required=True)
    pa.add_argument('--save', required=True)
    pa.add_argument('--desc_types', default='2d,3d_1,3d_2,fused_1,fused_2,concat_1,concat_2')
    pa.add_argument('--epochs', type=int, default=30)
    pa.add_argument('--batch', type=int, default=32)
    pa.add_argument('--lr', type=float, default=1e-3)
    pa.add_argument('--out', type=int, default=256)
    pa.add_argument('--margin', type=float, default=1.5)
    pa.add_argument('--gamma', type=float, default=5.0)
    pa.add_argument('--crop', type=int, default=64)
    pa.add_argument('--num_points', type=int, default=512)
    pa.add_argument('--device', choices=['cpu', 'cuda'], default=None)
    pa.add_argument('--seed', type=int, default=42)
    pa.add_argument('--intra_obj_neg', action='store_true')
    pa.add_argument('--use_steerer', action='store_true')
    pa.add_argument('--steerer_type', choices=['discrete', 'continuous'], default='discrete')
    pa.add_argument('--max_steerer_power', type=int, default=3)
    return pa.parse_args()

# ---------------------- 启动入口 ----------------------
if __name__ == "__main__":
    cfg = parse_args()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    train(cfg)
    print(f"\n✅ Training finished. Best model saved to {cfg.save}")