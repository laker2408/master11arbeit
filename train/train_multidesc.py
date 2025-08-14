#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train MultiDescriptor — Patch Descriptor 版
- Triplet/NewPatch（anchor-only steerer）
- HPatches（train_part=test；anchor-only；默认只训 image-only 四分支）
关键修复：
  * sys.path 注入（datasets/models 可被 import）
  * 预训练归一化：ImageNet mean/std（兼容旧 torchvision）
  * steerer 的 G 正交/斜对称 + 每步投影（兼容单/多卡）
  * p/n 恒等（不走 steerer 分支）
  * concat_* 线性降回 out_dim 再 L2Norm（已在模型里做）
  * 蒸馏：teacher(3d_1) no_grad；student(3d_2) 有梯度（均为 canonical，无 steerer）
  * margin 默认 0.7，分组学习率 + cosine 调度
"""

# ===== 路径注入：把“项目根 /home/chen/projects/master”加入 sys.path =====
from pathlib import Path
import sys
THIS = Path(__file__).resolve()
ROOT = THIS.parent.parent  # train/ 的上一级就是项目根
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# =======================================================================

import random, argparse, datetime
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

# ---------- 项目内部 ----------
from datasets import TripletDS, NewPatchDataset
from datasets.hpatches_split_dataset import HPatchesTripletFromSplit
from models   import MultiDescriptor
from losses   import FocalTriplet
try:
    from utils.steerer_utils import project_steerers
except Exception:
    project_steerers = None


# ===== 兼容旧 torchvision 的 ImageNet mean/std 获取 =====
def get_imagenet_mean_std():
    DEFAULT_MEAN = [0.485, 0.456, 0.406]
    DEFAULT_STD  = [0.229, 0.224, 0.225]
    try:
        from torchvision.models import ResNet18_Weights
        w = ResNet18_Weights.DEFAULT
        if hasattr(w, "meta"):
            mean = w.meta.get("mean", DEFAULT_MEAN)
            std  = w.meta.get("std",  DEFAULT_STD)
        else:
            mean, std = DEFAULT_MEAN, DEFAULT_STD
        return mean, std
    except Exception:
        return DEFAULT_MEAN, DEFAULT_STD


# ===== Patch 友好的数据增强（轻仿射；不裁不翻） =====
def make_patch_tfm(crop, pretrained_backbone: bool):
    if pretrained_backbone:
        IMAGENET_MEAN, IMAGENET_STD = get_imagenet_mean_std()
    else:
        IMAGENET_MEAN = [0.5, 0.5, 0.5]
        IMAGENET_STD  = [0.5, 0.5, 0.5]

    return transforms.Compose([
        transforms.Resize((crop, crop)),
        transforms.RandomAffine(degrees=8, translate=(0.05, 0.05), scale=(0.9, 1.1), shear=(-4, 4)),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def split_params_for_optimizer(net):
    head, backbone = [], []
    no_decay_head, no_decay_backbone = [], []
    for n, p in net.named_parameters():
        if not p.requires_grad:
            continue
        is_backbone = n.startswith('backbone.')
        is_bias_or_1d = (p.dim() == 1) or n.endswith('.bias')
        if is_backbone:
            (no_decay_backbone if is_bias_or_1d else backbone).append(p)
        else:
            (no_decay_head if is_bias_or_1d else head).append(p)
    return dict(
        head=head, backbone=backbone,
        no_decay_head=no_decay_head, no_decay_backbone=no_decay_backbone
    )


def linear_warmup_ratio(epoch, warmup_epochs):
    if warmup_epochs <= 0:
        return 1.0
    return min(1.0, float(epoch+1) / float(warmup_epochs))


def train(cfg):
    device  = torch.device(cfg.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    use_amp = False

    # AMP
    try:
        from torch.amp import GradScaler
        scaler = GradScaler('cuda', enabled=use_amp)
        from contextlib import nullcontext
        autocast_ctx = nullcontext
    except Exception:
        from torch.cuda.amp import GradScaler
        scaler = GradScaler(enabled=use_amp)
        from contextlib import nullcontext
        autocast_ctx = nullcontext

    # ----------------- 数据增强 -----------------
    print("Loading datasets...", flush=True)
    tfm_rgb  = make_patch_tfm(cfg.crop, pretrained_backbone=True)
    tfm_gray = transforms.Compose([transforms.Grayscale(num_output_channels=3), *make_patch_tfm(cfg.crop, True).transforms])

    # ----------------- 数据集：TripletDS / NewPatch -----------------
    ds_triplet  = TripletDS(cfg.patch_root, cfg.num_points, tfm_rgb, cfg.intra_obj_neg)
    ds_newpatch = NewPatchDataset(cfg.newpatch_root, cfg.num_points, tfm_rgb)

    dl_triplet  = DataLoader(ds_triplet,  cfg.batch, shuffle=True,  num_workers=4,
                             pin_memory=True, drop_last=True)
    dl_newpatch = DataLoader(ds_newpatch, cfg.batch, shuffle=True,  num_workers=4,
                             pin_memory=True, drop_last=True)

    # ----------------- HPatches（train_part=test；anchor-only） -----------------
    dl_hpatches, dl_hpatches_val = None, None
    if cfg.no_hpatches:
        print("HPatches disabled.")
    else:
        if cfg.hpatches_root is None:
            raise ValueError("未指定 --hpatches_root，但未开启 --no_hpatches。")
        pair_kinds = {'illum': ('illum',), 'view': ('view',), 'both': ('illum','view')}[cfg.hp_pair_kinds]

        ds_hpatches_train = HPatchesTripletFromSplit(
            cfg.hpatches_root, cfg.hp_splits_json,
            split_key=cfg.hp_split_key, part=cfg.hp_train_part,
            pair_kinds=pair_kinds, max_idx=cfg.hp_max_idx, tfm=tfm_gray
        )
        dl_hpatches = DataLoader(ds_hpatches_train, cfg.batch, shuffle=True, num_workers=4,
                                 pin_memory=True, drop_last=True)
        print(f"HPatches/{cfg.hp_split_key}/train_part={cfg.hp_train_part}: {len(ds_hpatches_train)} pairs")

        if cfg.hp_val_part != 'none':
            ds_hpatches_val = HPatchesTripletFromSplit(
                cfg.hpatches_root, cfg.hp_splits_json,
                split_key=cfg.hp_split_key, part=cfg.hp_val_part,
                pair_kinds=pair_kinds, max_idx=cfg.hp_max_idx, tfm=tfm_gray
            )
            dl_hpatches_val = DataLoader(ds_hpatches_val, cfg.batch, shuffle=False, num_workers=4,
                                         pin_memory=True, drop_last=False)
            print(f"HPatches/{cfg.hp_split_key}/val_part={cfg.hp_val_part}: {len(ds_hpatches_val)} pairs")
        else:
            print("HPatches validation disabled (hp_val_part=none).")

    print("Datasets ready.")

    # ----------------- 模型 & 优化器 -----------------
    net = MultiDescriptor(
        out_dim            = cfg.out,
        use_steerer        = cfg.use_steerer,
        steerer_type       = cfg.steerer_type,    # discrete / continuous / attn1 / attn2 / attn3
        enable_3d_complementarity = False,
        patch_friendly_backbone   = True,
    ).to(device)

    focal_triplet = FocalTriplet(cfg.margin, cfg.gamma)

    groups = split_params_for_optimizer(net)
    opt = torch.optim.AdamW([
        {'params': groups['backbone'],         'lr': cfg.lr_backbone, 'weight_decay': cfg.weight_decay},
        {'params': groups['no_decay_backbone'],'lr': cfg.lr_backbone, 'weight_decay': 0.0},
        {'params': groups['head'],             'lr': cfg.lr_head,     'weight_decay': cfg.weight_decay},
        {'params': groups['no_decay_head'],    'lr': cfg.lr_head,     'weight_decay': 0.0},
    ])

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)

    desc_types = [t.strip() for t in cfg.desc_types.split(',') if t.strip()]
    hp_types   = [t.strip() for t in cfg.hp_desc_types.split(',') if t.strip()]

    best = float('inf')
    global_step = 0

    # ---------- steerer 采样（anchor-only），含热身 ----------
    def _sample_anchor_steerer(ep):
        if not cfg.use_steerer:
            return None, 0, False
        # 热身：线性从 0 -> 1
        t = linear_warmup_ratio(ep-1, cfg.steerer_warmup_epochs)
        # 启用概率
        prob = cfg.steerer_prob_start + (cfg.steerer_prob_end - cfg.steerer_prob_start) * t
        enable = (random.random() < prob)
        if not enable:
            return None, 0, False

        if cfg.steerer_type == 'continuous':
            max_theta = np.pi * t      # 逐步放大到 ±pi
            theta = float(torch.empty(1).uniform_(-max_theta, max_theta).item())
            return theta, 0, True
        elif cfg.steerer_type == 'discrete':
            max_p = max(1, int(round(cfg.max_power * t)))   # 逐步放大到 max_power
            power = random.randint(1, max_p)
            return None, power, True
        else:
            # attn1/2/3 无额外参数
            return None, 0, True

    # ----------------- 训练循环 -----------------
    for ep in range(1, cfg.epochs + 1):
        net.train(); total, steps = 0.0, 0

        # ---------- (A) TripletDS / NewPatch ----------
        for phase, loader in [('Triplet', dl_triplet), ('NewPatch', dl_newpatch)]:
            for batch in tqdm(loader, desc=f"[Ep{ep}] {phase}", leave=False):
                if len(batch) < 6:
                    print(f"[WARN] {phase} batch unpack error"); continue
                a, p, n, ap, pp, np_ = [x.to(device) for x in batch[:6]]

                opt.zero_grad(set_to_none=True)
                with autocast_ctx():
                    theta_a, power_a, enable_a = _sample_anchor_steerer(ep)

                    # anchor：若启用 steerer，传随机参数；否则恒等
                    da = net(
                        a, ap,
                        theta=(theta_a if enable_a else None),
                        power=(power_a if enable_a else 0),
                        use_original_steerer=(cfg.use_steerer and enable_a)
                    )
                    # p/n：恒等（不走 steerer 分支，更干净）
                    dp = net(p, pp, theta=None, power=0, use_original_steerer=False)
                    dn = net(n, np_, theta=None, power=0, use_original_steerer=False)

                    # Triplet（对 desc_types 平均）
                    loss_trip = sum(focal_triplet(da[t], dp[t], dn[t]) for t in desc_types) / max(1, len(desc_types))

                    # --------- 3d_1 -> 3d_2 蒸馏（canonical，无 steerer；teacher no_grad） ---------
                    with torch.no_grad():
                        a_t = net(a, ap, desc_type='3d_1', use_original_steerer=False)
                        p_t = net(p, pp, desc_type='3d_1', use_original_steerer=False)
                        n_t = net(n, np_, desc_type='3d_1', use_original_steerer=False)
                    a_s = net(a, desc_type='3d_2', use_original_steerer=False)
                    p_s = net(p, desc_type='3d_2', use_original_steerer=False)
                    n_s = net(n, desc_type='3d_2', use_original_steerer=False)

                    loss_distill = (F.mse_loss(a_s, a_t) +
                                    F.mse_loss(p_s, p_t) +
                                    F.mse_loss(n_s, n_t)) / 3.0

                    loss = loss_trip + cfg.distill_w * loss_distill

                loss.backward()
                opt.step()
                scheduler.step(epoch=ep-1) if hasattr(scheduler, "step") else None
                if project_steerers is not None:
                    try: project_steerers(net)
                    except Exception: pass

                total += float(loss.item()); steps += 1
                global_step += 1

        # ---------- (B) HPatches（train_part=test；anchor-only；默认只训 image-only 四分支） ----------
        if (not cfg.no_hpatches) and (dl_hpatches is not None):
            for batch in tqdm(dl_hpatches, desc=f"[Ep{ep}] HPatches (train_part={cfg.hp_train_part})", leave=False):
                a, p, n = (x.to(device) for x in batch[:3])
                opt.zero_grad(set_to_none=True)
                theta_a, power_a, enable_a = _sample_anchor_steerer(ep)
                with torch.no_grad():
                    pass
                # 注意：HPatches 段不做蒸馏，只做 image-only 分支的 triplet
                losses = []
                for t in hp_types:
                    da = net(a, desc_type=t,
                             theta=(theta_a if enable_a else None),
                             power=(power_a if enable_a else 0),
                             use_original_steerer=(cfg.use_steerer and enable_a))
                    dp = net(p, desc_type=t, theta=None, power=0, use_original_steerer=False)
                    dn = net(n, desc_type=t, theta=None, power=0, use_original_steerer=False)
                    losses.append(focal_triplet(da, dp, dn))
                loss = sum(losses) / max(1, len(losses))

                loss.backward()
                opt.step()
                if project_steerers is not None:
                    try: project_steerers(net)
                    except Exception: pass

                total += float(loss.item()); steps += 1
                global_step += 1

        if steps == 0:
            print(f"[Ep{ep}] No valid batches processed!"); continue

        avg = total / steps
        print(f"[Ep{ep}] avg_loss = {avg:.4f}", flush=True)

        # ---------- (C) 验证（若开启，保持与训练一致的 steerer 策略） ----------
        if (not cfg.no_hpatches) and dl_hpatches_val is not None and len(dl_hpatches_val.dataset) > 0:
            net.eval(); vtot, vsteps = 0.0, 0
            with torch.no_grad():
                for a, p, n in dl_hpatches_val:
                    a, p, n = (x.to(device) for x in (a, p, n))
                    theta_a, power_a, enable_a = _sample_anchor_steerer(ep)
                    vlosses = []
                    for t in hp_types:
                        da = net(a, desc_type=t,
                                 theta=(theta_a if enable_a else None),
                                 power=(power_a if enable_a else 0),
                                 use_original_steerer=(cfg.use_steerer and enable_a))
                        dp = net(p, desc_type=t, theta=None, power=0, use_original_steerer=False)
                        dn = net(n, desc_type=t, theta=None, power=0, use_original_steerer=False)
                        vlosses.append(focal_triplet(da, dp, dn))
                    vtot += float(sum(vlosses) / max(1, len(vlosses))); vsteps += 1
            print(f"     val_loss(HP:{cfg.hp_split_key}/{cfg.hp_val_part}) = {vtot / max(vsteps,1):.4f}")
            net.train()

        # ---------- (D) 保存最优 ----------
        if avg < best:
            best = avg
            torch.save({
                'epoch': ep, 'avg_loss': avg,
                'state_dict': net.state_dict(),
                'desc_types': desc_types,
                'hp_desc_types': hp_types,
                'steerer_cfg': {'use_steerer': cfg.use_steerer, 'steerer_type': cfg.steerer_type},
                'distill_w': cfg.distill_w,
                'time': datetime.datetime.now().isoformat(timespec='seconds')
            }, cfg.save)
            print("New best saved:", cfg.save, flush=True)


def parse_args():
    pa = argparse.ArgumentParser()
    pa.add_argument('--patch_root',    required=True)
    pa.add_argument('--newpatch_root', required=True)
    pa.add_argument('--save',          required=True)

    # HPatches
    pa.add_argument('--hpatches_root', required=False, default=None)
    pa.add_argument('--hp_splits_json', default='/home/chen/projects/hpatches-benchmark/tasks/splits/splits.json')
    pa.add_argument('--hp_split_key', choices=['illum','view','full','a','b','c'], default='full')
    pa.add_argument('--hp_pair_kinds', choices=['illum','view','both'], default='both',
                    help='用 test 训练通常建议 both（illum+view 全开）')
    pa.add_argument('--hp_desc_types', default='2d,3d_2,fused_2,concat_2',
                    help='HPatches 阶段优化的分支（image-only）')
    pa.add_argument('--hp_max_idx', type=int, default=50)
    pa.add_argument('--no_hpatches', action='store_true')

    # 关键：HPatches 用哪个部分（默认 test 训练，验证关）
    pa.add_argument('--hp_train_part', choices=['train','test'], default='test',
                    help='HPatches 用于训练的分区（默认 test）')
    pa.add_argument('--hp_val_part', choices=['train','test','none'], default='none',
                    help='HPatches 用于验证的分区（默认 none 关闭验证）')

    # 训练超参
    pa.add_argument('--epochs', type=int,   default=30)
    pa.add_argument('--batch',  type=int,   default=32)
    pa.add_argument('--lr_backbone', type=float, default=1e-4)
    pa.add_argument('--lr_head',     type=float, default=5e-4)
    pa.add_argument('--weight_decay', type=float, default=1e-4)
    pa.add_argument('--out',    type=int,   default=256)
    pa.add_argument('--margin', type=float, default=0.7)   # ★ 更合理的缺省
    pa.add_argument('--gamma',  type=float, default=3.0)
    pa.add_argument('--crop',   type=int,   default=64)
    pa.add_argument('--num_points', type=int, default=512)

    # Stage A/B 分支/steerer（注意：--use_steerer 控制两阶段是否启用）
    pa.add_argument('--desc_types', default='2d,3d_2,fused_2,concat_2,3d_1,fused_1,concat_1')
    pa.add_argument('--use_steerer', action='store_true')
    pa.add_argument('--steerer_type', choices=['discrete','continuous','attn1','attn2','attn3'], default='discrete')
    pa.add_argument('--max_power', type=int, default=3)

    # steerer 热身与启用概率
    pa.add_argument('--steerer_warmup_epochs', type=int, default=5)
    pa.add_argument('--steerer_prob_start', type=float, default=0.3)
    pa.add_argument('--steerer_prob_end',   type=float, default=1.0)

    # 蒸馏
    pa.add_argument('--distill_w', type=float, default=0.2)

    # 设备
    pa.add_argument('--device', choices=['cpu', 'cuda'], default=None)
    pa.add_argument('--seed',   type=int, default=42)
    pa.add_argument('--intra_obj_neg', action='store_true')

    return pa.parse_args()


if __name__ == '__main__':
    cfg = parse_args()
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(cfg.seed)
    train(cfg)
    print(f"\nTraining finished. Best model saved to {cfg.save}")
