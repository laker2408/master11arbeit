#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train MultiDescriptor — Patch Descriptor 版
- Triplet/NewPatch（anchor-only steerer）
- HPatches（train_part=test；anchor-only；默认只训 image-only 四分支）
"""

from pathlib import Path
import sys
THIS = Path(__file__).resolve()
ROOT = THIS.parent.parent  # train/ 的上一级就是项目根
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import random, argparse, datetime
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

# ---------- 项目内部 ----------
from datasets import TripletDS, NewPatchDataset
# 注意：你只有 hpatches_dataset.py，所以从这里导入
from datasets.hpatches_dataset import HPatchesTripletFromSplit
from models   import MultiDescriptor
from losses import TripletLoss, FocalTriplet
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


def _seed_worker(_):
    s = torch.initial_seed() % 2**31
    random.seed(s); np.random.seed(s)


# ====== 统计工具 ======
def _dist_l2_unit(x, y):
    # 假设 x,y 已 L2 归一化：L2 与余弦等价
    return torch.norm(x - y, dim=1)

def _print_core_stats(phase, da, dp, dn, margin):
    # 仅用 2D 分支做代表统计
    da2d, dp2d, dn2d = da['2d'], dp['2d'], dn['2d']
    dap = _dist_l2_unit(da2d, dp2d); dan = _dist_l2_unit(da2d, dn2d)
    viol = (dap + margin > dan).float().mean().item()
    print(f"[stat:{phase}] d(ap)={dap.mean():.3f}  d(an)={dan.mean():.3f}  viol={viol:.1%}")

def _print_recall1(phase, da, dp, dn):
    with torch.no_grad():
        A = da['2d']                      # (B,D)
        C = torch.cat([dp['2d'], dn['2d']], dim=0)  # (2B,D)
        Dmat = torch.cdist(A, C, p=2)     # (B,2B)
        idx  = torch.argmin(Dmat, dim=1)  # Top-1
        B = A.size(0)
        correct = ((idx < B) & (idx == torch.arange(B, device=idx.device))).float().mean().item()
        print(f"[R@1:{phase}] in-batch top1={correct:.1%}")

def _print_norm_and_var(da):
    with torch.no_grad():
        mean_norms = {k: v.norm(dim=1).mean().item() for k,v in da.items()}
        x = torch.cat([v for v in da.values()], dim=1)
        var_batch = x.var(dim=0).mean().item()
        s_norms = " ".join([f"{k}:{mean_norms[k]:.3f}" for k in sorted(mean_norms)])
        print(f"[norm] {s_norms} | batch_var:{var_batch:.4f}")

def _print_grad_norm(net):
    total = 0.0
    for p in net.parameters():
        if p.grad is not None:
            g = p.grad.norm(2).item()
            total += g * g
    print(f"[grad] L2_norm={(total**0.5):.3f}")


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

    # HPatches：用“确定性”增强，避免 A/P 随机错位
    IMAGENET_MEAN, IMAGENET_STD = get_imagenet_mean_std()
    tfm_hpatches = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((cfg.crop, cfg.crop)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    # ----------------- 数据集：TripletDS / NewPatch -----------------
    ds_triplet  = TripletDS(cfg.patch_root, cfg.num_points, tfm_rgb, cfg.intra_obj_neg)
    ds_newpatch = NewPatchDataset(cfg.newpatch_root, cfg.num_points, tfm_rgb)

    dl_triplet  = DataLoader(ds_triplet,  cfg.batch, shuffle=True,  num_workers=4,
                             pin_memory=True, drop_last=True, worker_init_fn=_seed_worker)
    dl_newpatch = DataLoader(ds_newpatch, cfg.batch, shuffle=True,  num_workers=4,
                             pin_memory=True, drop_last=True, worker_init_fn=_seed_worker)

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
            pair_kinds=pair_kinds, max_idx=cfg.hp_max_idx, tfm=tfm_hpatches
        )
        dl_hpatches = DataLoader(ds_hpatches_train, cfg.batch, shuffle=True, num_workers=4,
                                 pin_memory=True, drop_last=True, worker_init_fn=_seed_worker)
        print(f"HPatches/{cfg.hp_split_key}/train_part={cfg.hp_train_part}: {len(ds_hpatches_train)} pairs")

        if cfg.hp_val_part != 'none':
            ds_hpatches_val = HPatchesTripletFromSplit(
                cfg.hpatches_root, cfg.hp_splits_json,
                split_key=cfg.hp_split_key, part=cfg.hp_val_part,
                pair_kinds=pair_kinds, max_idx=cfg.hp_max_idx, tfm=tfm_hpatches
            )
            dl_hpatches_val = DataLoader(ds_hpatches_val, cfg.batch, shuffle=False, num_workers=4,
                                         pin_memory=True, drop_last=False, worker_init_fn=_seed_worker)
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

   # focal_triplet = FocalTriplet(cfg.margin, cfg.gamma)
    triplet = TripletLoss(margin=cfg.margin, metric="sqeuclidean", smooth=10.0, swap=True)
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
    steer_on = steer_cnt = 0  # 统计 steerer 启用率

    def _sample_anchor_steerer(ep):
        nonlocal steer_on, steer_cnt
        if not cfg.use_steerer:
            return None, 0, False
        t = linear_warmup_ratio(ep-1, cfg.steerer_warmup_epochs)  # 热身 0→1
        prob = cfg.steerer_prob_start + (cfg.steerer_prob_end - cfg.steerer_prob_start) * t
        enable = (random.random() < prob)
        if not enable:
            steer_cnt += 1
            return None, 0, False

        if cfg.steerer_type == 'continuous':
            max_theta = np.pi * t
            theta = float(torch.empty(1).uniform_(-max_theta, max_theta).item())
            steer_on += 1; steer_cnt += 1
            return theta, 0, True
        elif cfg.steerer_type == 'discrete':
            max_p = max(1, int(round(cfg.max_power * t)))
            power = random.randint(1, max_p)
            steer_on += 1; steer_cnt += 1
            return None, power, True
        else:
            steer_on += 1; steer_cnt += 1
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
                    # p/n：恒等（不走 steerer 分支）
                    dp = net(p, pp, theta=None, power=0, use_original_steerer=False)
                    dn = net(n, np_, theta=None, power=0, use_original_steerer=False)

                    # Triplet（对 desc_types 平均）
                    #loss_trip = sum(focal_triplet(da[t], dp[t], dn[t]) for t in desc_types) / max(1, len(desc_types))
                    loss_trip = sum(triplet(da[t], dp[t], dn[t]) for t in desc_types) / max(1, len(desc_types))


                    # --------- 3d_1 -> 3d_2 蒸馏 ---------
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

                # 统计（先 backward 再看梯度更直观；norm/R@1与梯度无关也可提前）
                loss.backward()

                # ---- 健康度统计：每 stat_every 次输出一次 ----
                if global_step % cfg.stat_every == 0:
                    try:
                        _print_core_stats(phase, da, dp, dn, cfg.margin)
                    except Exception:
                        pass
                if global_step % cfg.r1_every == 0:
                    try:
                        _print_recall1(phase, da, dp, dn)
                    except Exception:
                        pass
                    try:
                        _print_norm_and_var(da)
                    except Exception:
                        pass
                    try:
                        _print_grad_norm(net)
                    except Exception:
                        pass
                    if cfg.use_steerer and steer_cnt:
                        rate = steer_on / max(steer_cnt, 1)
                        print(f"[steerer] enable_rate={rate:.1%}")
                        steer_on = 0; steer_cnt = 0

                opt.step()
                if project_steerers is not None:
                    try: project_steerers(net)
                    except Exception: pass

                total += float(loss.item()); steps += 1
                global_step += 1

        # ---------- (B) HPatches（anchor-only；image-only 分支） ----------
        if (not cfg.no_hpatches) and (dl_hpatches is not None):
            for batch in tqdm(dl_hpatches, desc=f"[Ep{ep}] HPatches (train_part={cfg.hp_train_part})", leave=False):
                a, p, n = (x.to(device) for x in batch[:3])
                opt.zero_grad(set_to_none=True)
                theta_a, power_a, enable_a = _sample_anchor_steerer(ep)

                # 只对 image-only 分支做 Triplet
                losses = []
                da_cache = None  # 复用 2d 分支的前向用于统计
                for t in hp_types:
                    da_t = net(a, desc_type=t,
                               theta=(theta_a if enable_a else None),
                               power=(power_a if enable_a else 0),
                               use_original_steerer=(cfg.use_steerer and enable_a))
                    dp_t = net(p, desc_type=t, theta=None, power=0, use_original_steerer=False)
                    dn_t = net(n, desc_type=t, theta=None, power=0, use_original_steerer=False)
                    #losses.append(focal_triplet(da_t, dp_t, dn_t))
                    losses.append(triplet(da_t, dp_t, dn_t))
                    if t == '2d':
                        # 临时拼成 dict 以复用统计函数
                        da_cache = {'2d': da_t}; dp_cache = {'2d': dp_t}; dn_cache = {'2d': dn_t}

                loss = sum(losses) / max(1, len(losses))
                loss.backward()

                # 统计（只基于 2D 分支一次）
                if da_cache is not None:
                    if global_step % cfg.stat_every == 0:
                        try:
                            _print_core_stats("HPatches", da_cache, dp_cache, dn_cache, cfg.margin)
                        except Exception:
                            pass
                    if global_step % cfg.r1_every == 0:
                        try:
                            _print_recall1("HPatches", da_cache, dp_cache, dn_cache)
                        except Exception:
                            pass
                        try:
                            _print_norm_and_var(da_cache)
                        except Exception:
                            pass
                        try:
                            _print_grad_norm(net)
                        except Exception:
                            pass
                        if cfg.use_steerer and steer_cnt:
                            rate = steer_on / max(steer_cnt, 1)
                            print(f"[steerer] enable_rate={rate:.1%}")
                            steer_on = 0; steer_cnt = 0

                opt.step()
                if project_steerers is not None:
                    try: project_steerers(net)
                    except Exception: pass

                total += float(loss.item()); steps += 1
                global_step += 1

        if steps == 0:
            print(f"[Ep{ep}] No valid batches processed!"); continue

        # 每个 epoch 结束再 step 一次 LR（CosineAnnealing）
        if hasattr(scheduler, "step"):
            scheduler.step()

        avg = total / steps
        print(f"[Ep{ep}] avg_loss = {avg:.4f}", flush=True)

        # ---------- (C) 验证 ----------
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
                        #vlosses.append(focal_triplet(da, dp, dn))
                        vlosses.append(triplet(da, dp, dn))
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
    pa.add_argument('--hp_fold', type=int, choices=[0,1,2,3], default=None,
        help='0=不用HPatches，1=Set A，2=Set B，3=Set C；若设置，将覆盖 --hp_split_key/--no_hpatches')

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
    pa.add_argument('--margin', type=float, default=0.7)
    pa.add_argument('--gamma',  type=float, default=3.0)
    pa.add_argument('--crop',   type=int,   default=64)
    pa.add_argument('--num_points', type=int, default=512)

    # Stage A/B 分支/steerer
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

    # ===== 新增：统计打印频率 =====
    pa.add_argument('--stat_every', type=int, default=100, help='每多少个 step 打印一次 d(ap)/d(an)/viol')
    pa.add_argument('--r1_every',   type=int, default=200, help='每多少个 step 打印一次 Recall@1/范数/梯度')

    return pa.parse_args()


if __name__ == '__main__':
    cfg = parse_args()

    # ---- 将整数折映射到 split_key / no_hpatches ----
    if cfg.hp_fold is not None:
        if cfg.hp_fold == 0:
            cfg.no_hpatches = True
            print("[HPatches] hp_fold=0 → 禁用 HPatches。")
        else:
            fold_map = {1: 'a', 2: 'b', 3: 'c'}
            if cfg.hp_fold not in fold_map:
                raise ValueError("--hp_fold 只能是 0/1/2/3")
            cfg.hp_split_key = fold_map[cfg.hp_fold]
            cfg.no_hpatches = False
            print(f"[HPatches] hp_fold={cfg.hp_fold} → 使用 split_key='{cfg.hp_split_key}'.")

    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(cfg.seed)

    train(cfg)
    print(f"\nTraining finished. Best model saved to {cfg.save}")
