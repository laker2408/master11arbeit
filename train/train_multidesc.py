#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train MultiDescriptor with optional Rotation-Steerer + 自蒸馏
------------------------------------------------------------
· 不传 --hp_use_split           → 用全部 116 条 HPatches（旧行为）
· 传   --hp_use_split           → 前 N (默认 80) 条序列训练，其余验证
· 可选 --hp_max_idx <M>         → 每张大图最多 patch 行 (默认 50，裁 80 行就设 80)
"""

import sys, random, argparse, datetime
from pathlib import Path
sys.path += [str(Path(__file__).resolve().parent.parent),
             str(Path(__file__).resolve().parent)]

import numpy as np
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

# ---------- 项目内部 ----------
from datasets import TripletDS, NewPatchDataset, HPatchesTripletDS
from models   import MultiDescriptor
from losses   import FocalTriplet


# -------------------------------------------------- 训练函数
def train(cfg):
    device  = torch.device(cfg.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    use_amp = False                           # ✅ 完全禁用 AMP

    from torch.cuda.amp import GradScaler
    scaler = GradScaler(enabled=use_amp)

    from contextlib import nullcontext
    autocast_ctx = nullcontext               # 不再使用 autocast

    # ----------------- 数据增强 -----------------
    tfm_rgb = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.RandomResizedCrop(cfg.crop, (0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.1, 0.1, 0.1, 0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
    tfm_gray = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),   # ← 必加
        transforms.Resize((64, 64)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])

    # ----------------- 数据集 -----------------
    print("📂 Loading datasets...", flush=True)
    ds_triplet  = TripletDS(cfg.patch_root, cfg.num_points, tfm_rgb, cfg.intra_obj_neg)
    ds_newpatch = NewPatchDataset(cfg.newpatch_root, cfg.num_points, tfm_rgb)

    # --------- HPatches：旧模式 vs. 新 split ----------
    if cfg.hp_use_split:
        ds_hpatches_train = HPatchesTripletDS(
            cfg.hpatches_root, tfm_gray,
            split='train',
            train_sequences=cfg.hp_train_sequences,
            max_idx=cfg.hp_max_idx
        )
        ds_hpatches_test  = HPatchesTripletDS(
            cfg.hpatches_root, tfm_gray,
            split='test',
            train_sequences=cfg.hp_train_sequences,
            max_idx=cfg.hp_max_idx
        )
        dl_hpatches       = DataLoader(
            ds_hpatches_train, cfg.batch, shuffle=True, num_workers=4,
            pin_memory=True, drop_last=True)
        dl_hpatches_val   = DataLoader(
            ds_hpatches_test, cfg.batch, shuffle=False, num_workers=4,
            pin_memory=True, drop_last=False)
        print(f"✅ HPatches split: {len(ds_hpatches_train)} train / "
              f"{len(ds_hpatches_test)} val")
    else:
        ds_hpatches = HPatchesTripletDS(
            cfg.hpatches_root, tfm_gray, max_idx=cfg.hp_max_idx)
        dl_hpatches = DataLoader(
            ds_hpatches, cfg.batch, shuffle=True, num_workers=4,
            pin_memory=True, drop_last=True)
        dl_hpatches_val = None
        print(f"✅ HPatches (旧模式): {len(ds_hpatches)} pairs")

    print("✅ Datasets ready")

    dl_triplet  = DataLoader(ds_triplet,  cfg.batch, shuffle=True,  num_workers=4,
                             pin_memory=True, drop_last=True)
    dl_newpatch = DataLoader(ds_newpatch, cfg.batch, shuffle=True,  num_workers=4,
                             pin_memory=True, drop_last=True)

    # ----------------- 构建模型 -----------------
    net = MultiDescriptor(
        out_dim            = cfg.out,
        use_steerer        = cfg.use_steerer,
        steerer_type       = cfg.steerer_type,
        use_self_attention = cfg.use_self_attention,
        self_attention_steerer=None
    ).to(device)

    focal_triplet = FocalTriplet(cfg.margin, cfg.gamma)
    opt           = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=1e-4)

    best, desc_types = float('inf'), cfg.desc_types.split(',')
    valid2d = [t for t in desc_types if ('2d' in t or 'fused' in t or 'concat' in t)]

    # ----------------- 训练循环 -----------------
    for ep in range(1, cfg.epochs + 1):
        net.train(); total, steps = 0.0, 0

        # ---------- (A) TripletDS / NewPatchDataset ----------
        for phase, loader in [('Triplet', dl_triplet), ('NewPatch', dl_newpatch)]:
            for batch in tqdm(loader, desc=f"[Ep{ep}] {phase}", leave=False):
                if len(batch) < 6:
                    print(f"❌ {phase} batch unpack error"); continue
                a, p, n, ap, pp, np_ = [x.to(device) for x in batch[:6]]

                opt.zero_grad(set_to_none=True)
                with autocast_ctx():
                    da = net(a, ap, use_original_steerer=True)
                    dp = net(p, pp, use_original_steerer=True)
                    dn = net(n, np_, use_original_steerer=True)

                    # (1) Triplet 损失
                    loss_trip = sum(focal_triplet(da[t], dp[t], dn[t])
                                    for t in desc_types) / len(desc_types)

                    # (2) 3d_1 → 3d_2 蒸馏
                    dist_a = F.mse_loss(da['3d_2'], da['3d_1'].detach())
                    dist_p = F.mse_loss(dp['3d_2'], dp['3d_1'].detach())
                    dist_n = F.mse_loss(dn['3d_2'], dn['3d_1'].detach())
                    loss_distill = (dist_a + dist_p + dist_n) / 3

                    loss = loss_trip + cfg.distill_w * loss_distill

                scaler.scale(loss).backward()
                scaler.step(opt); scaler.update()
                total += loss.item(); steps += 1

        # ---------- (B) HPatches ----------
        if valid2d:
            for batch in tqdm(dl_hpatches, desc=f"[Ep{ep}] HPatches", leave=False):
                a, p, n = (x.to(device) for x in batch[:3])  # 3-channel
                dummy   = torch.zeros(a.size(0), cfg.num_points, 3,
                                      device=device, dtype=a.dtype)

                opt.zero_grad(set_to_none=True)
                with autocast_ctx():
                    da = net(a, dummy, use_original_steerer=True)
                    dp = net(p, dummy, use_original_steerer=True)
                    dn = net(n, dummy, use_original_steerer=True)
                    loss = sum(focal_triplet(da[t], dp[t], dn[t])
                               for t in valid2d) / len(valid2d)

                scaler.scale(loss).backward()
                scaler.step(opt); scaler.update()
                total += loss.item(); steps += 1

        if steps == 0:
            print(f"⚠️  [Ep{ep}] No valid batches processed!"); continue

        avg = total / steps
        print(f"[Ep{ep}] avg_loss = {avg:.4f}", flush=True)

        # ---------- (C) (可选) 验证 ----------
        if cfg.hp_use_split and dl_hpatches_val is not None and len(dl_hpatches_val.dataset) > 0:
            net.eval(); vtot, vsteps = 0.0, 0
            with torch.no_grad():
                for a, p, n in dl_hpatches_val:
                    a, p, n = (x.to(device) for x in (a, p, n))
                    dummy   = torch.zeros(a.size(0), cfg.num_points, 3,
                                          device=device, dtype=a.dtype)
                    da = net(a, dummy, use_original_steerer=True)
                    dp = net(p, dummy, use_original_steerer=True)
                    dn = net(n, dummy, use_original_steerer=True)
                    vloss = sum(focal_triplet(da[t], dp[t], dn[t])
                                for t in valid2d) / len(valid2d)
                    vtot += vloss.item(); vsteps += 1
            print(f"     val_loss = {vtot / vsteps:.4f}")
            net.train()

        # ---------- (D) 保存最优 ----------
        if avg < best:
            best = avg
            torch.save({
                'epoch': ep, 'avg_loss': avg,
                'state_dict': net.state_dict(),
                'desc_types': desc_types,
                'steerer_cfg': {
                    'use_steerer': cfg.use_steerer,
                    'steerer_type': cfg.steerer_type,
                    'use_self_attention': cfg.use_self_attention
                },
                'distill_w': cfg.distill_w,
                'time': datetime.datetime.now().isoformat(timespec='seconds')
            }, cfg.save)
            print(" 🔥 New best saved:", cfg.save, flush=True)


# -------------------------------------------------- CLI
def parse_args():
    pa = argparse.ArgumentParser()
    pa.add_argument('--patch_root',    required=True)
    pa.add_argument('--hpatches_root', required=True)
    pa.add_argument('--newpatch_root', required=True)
    pa.add_argument('--save',         required=True)

    # 训练超参
    pa.add_argument('--epochs', type=int,   default=30)
    pa.add_argument('--batch',  type=int,   default=32)
    pa.add_argument('--lr',     type=float, default=1e-3)
    pa.add_argument('--out',    type=int,   default=256)
    pa.add_argument('--margin', type=float, default=1.5)
    pa.add_argument('--gamma',  type=float, default=5.0)
    pa.add_argument('--crop',   type=int,   default=64)
    pa.add_argument('--num_points', type=int, default=512)

    # 描述子 / steerer 选项
    pa.add_argument('--desc_types',
        default='2d,3d_1,3d_2,fused_1,fused_2,concat_1,concat_2')
    pa.add_argument('--use_steerer',      action='store_true')
    pa.add_argument('--steerer_type',     default='discrete')
    pa.add_argument('--use_self_attention', action='store_true')

    # 蒸馏权重
    pa.add_argument('--distill_w', type=float, default=0.5)

    # 设备 / 其他
    pa.add_argument('--device', choices=['cpu', 'cuda'], default=None)
    pa.add_argument('--seed',   type=int, default=42)
    pa.add_argument('--intra_obj_neg', action='store_true')

    # ---------- 新增：HPatches 切分参数 ----------
    pa.add_argument('--hp_use_split', action='store_true',
                    help='启用“前 N 序列训练 / 其余验证”')
    pa.add_argument('--hp_train_sequences', type=int, default=80,
                    help='训练集使用的序列数量 (默认 80)')
    pa.add_argument('--hp_max_idx', type=int, default=50,
                    help='每幅大图最多 patch 行；若裁成 80 行 patch 就设 80')

    return pa.parse_args()


# -------------------------------------------------- Main
if __name__ == '__main__':
    cfg = parse_args()
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(cfg.seed)
    train(cfg)
    print(f"\n✅ Training finished. Best model saved to {cfg.save}")
