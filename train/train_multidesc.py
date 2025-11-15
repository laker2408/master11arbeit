#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train MultiDescriptor - Patch Descriptor 版
- Triplet/NewPatch（anchor-only steerer）
- HPatches（train_part 可选；anchor-only；默认只训 image-only 四分支）
- NewPatch 加入"噪声三件套"：JPEG 压缩 + 加性高斯 + 轻模糊
- 合入：难度加权 InfoNCE（CE），仅在 NewPatch 阶段对 a→p 计算
  总损失: Triplet + distill_w * Distill(MSE) + lambda_ce * CE
  最佳模型保存判据：avg_trip + avg_ce 最小
"""

from pathlib import Path
import sys
THIS = Path(__file__).resolve()
ROOT = THIS.parent.parent  # train/ 的上一级就是项目根
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import io
import random
import argparse
import datetime
import numpy as np
import math
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

# ---------- 项目内部 ----------
from datasets import TripletDS, NewPatchDataset
from samplers.grouped_batch_sampler import GroupedBatchSampler
from datasets.hpatches_dataset import HPatchesTripletFromSplit
from models import MultiDescriptor
from losses import FocalTriplet, BatchFocalTriplet
try:
    from utils.steerer_utils import project_steerers
except Exception:
    project_steerers = None


# ===== 兼容旧 torchvision 的 ImageNet mean/std 获取 =====
def get_imagenet_mean_std():
    DEFAULT_MEAN = [0.485, 0.456, 0.406]
    DEFAULT_STD = [0.229, 0.224, 0.225]
    try:
        from torchvision.models import ResNet18_Weights
        w = ResNet18_Weights.DEFAULT
        if hasattr(w, "meta"):
            mean = w.meta.get("mean", DEFAULT_MEAN)
            std = w.meta.get("std", DEFAULT_STD)
        else:
            mean, std = DEFAULT_MEAN, DEFAULT_STD
        return mean, std
    except Exception:
        return DEFAULT_MEAN, DEFAULT_STD


# ===== 常见图像噪声增强（三件套） =====
class RandomJpegCompression:
    """在 [min_q, max_q] 内随机选 JPEG 质量重新编码，产生压缩伪影。输入/输出: PIL.Image"""
    def __init__(self, min_q=40, max_q=95, p=0.5):
        assert 1 <= min_q <= max_q <= 100
        self.min_q, self.max_q, self.p = int(min_q), int(max_q), float(p)

    def __call__(self, img: Image.Image):
        if random.random() >= self.p:
            return img
        buf = io.BytesIO()
        q = random.randint(self.min_q, self.max_q)
        img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        out = Image.open(buf).convert("RGB")
        out = out.copy()   # 重要：脱离 buf
        buf.close()
        return out


class RandomGaussianNoise:
    """加性高斯噪声（输入/输出: Tensor[C,H,W] in [0,1]；输出 clamp 到 [0,1]）"""
    def __init__(self, sigma_min=0.0, sigma_max=0.05, p=0.5):
        assert 0 <= sigma_min <= sigma_max
        self.smin, self.smax, self.p = float(sigma_min), float(sigma_max), float(p)

    def __call__(self, x):
        if random.random() >= self.p or self.smax <= 1e-8:
            return x
        sigma = random.uniform(self.smin, self.smax)
        noise = torch.randn_like(x) * sigma
        y = x + noise
        return y.clamp_(0.0, 1.0)


# ===== Patch 友好的数据增强（轻仿射；不裁不翻） =====
def make_patch_tfm(crop, pretrained_backbone: bool):
    if pretrained_backbone:
        IMAGENET_MEAN, IMAGENET_STD = get_imagenet_mean_std()
    else:
        IMAGENET_MEAN = [0.5, 0.5, 0.5]
        IMAGENET_STD = [0.5, 0.5, 0.5]

    return transforms.Compose([
        transforms.Resize((crop, crop)),
        transforms.RandomAffine(degrees=8, translate=(0.05, 0.05), scale=(0.9, 1.1), shear=(-4, 4)),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

# ===== 带噪声的版本（JPEG + 轻模糊 + 高斯） =====
def make_patch_tfm_with_noise(
    crop,
    pretrained_backbone: bool,
    jpeg_min=50, jpeg_max=95, jpeg_p=0.3,
    blur_sigma_min=0.1, blur_sigma_max=1.0, blur_p=0.2,
    gauss_min=0.0, gauss_max=0.03, gauss_p=0.5,
):
    if pretrained_backbone:
        IMAGENET_MEAN, IMAGENET_STD = get_imagenet_mean_std()
    else:
        IMAGENET_MEAN = [0.5, 0.5, 0.5]
        IMAGENET_STD = [0.5, 0.5, 0.5]

    # PIL 级别（JPEG、几何、颜色、模糊）
    tfm_pil = transforms.Compose([
        RandomJpegCompression(jpeg_min, jpeg_max, p=jpeg_p),
        transforms.Resize((crop, crop)),
        transforms.RandomAffine(degrees=8, translate=(0.05, 0.05), scale=(0.9, 1.1), shear=(-4, 4)),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(blur_sigma_min, blur_sigma_max))], p=blur_p),
    ])

    # Tensor 级别（ToTensor → 高斯噪声 → Normalize）
    tfm_tensor = transforms.Compose([
        transforms.ToTensor(),
        RandomGaussianNoise(gauss_min, gauss_max, p=gauss_p),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    def _tfm(img_pil: Image.Image):
        img_pil = tfm_pil(img_pil.convert("RGB"))
        return tfm_tensor(img_pil)
    return _tfm


# ===== HPatches：确定性增强（resize+norm） =====
def make_hpatches_tfm(crop):
    IMAGENET_MEAN, IMAGENET_STD = get_imagenet_mean_std()
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((crop, crop)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

# ====== 一些小工具 ======
def _seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)

def _dist_l2_unit(x, y):
    # 假设 x,y 已 L2 归一化：L2 与余弦等价
    return torch.norm(x - y, dim=1)

def _print_core_stats(phase, da, dp, dn, margin):
    # 仅用 2D 分支做代表统计
    da2d, dp2d, dn2d = da['2d'], dp['2d'], dn['2d']
    dap = _dist_l2_unit(da2d, dp2d)
    dan = _dist_l2_unit(da2d, dn2d)
    viol = (dap + margin > dan).float().mean().item()
    print(f"[stat:{phase}] d(ap)={dap.mean():.3f}  d(an)={dan.mean():.3f}  viol={viol:.1%}")

def _print_recall1(phase, da, dp, dn):
    with torch.no_grad():
        A = da['2d']  # (B,D)
        C = torch.cat([dp['2d'], dn['2d']], dim=0)  # (2B,D)
        Dmat = torch.cdist(A, C, p=2)  # (B,2B)
        idx = torch.argmin(Dmat, dim=1)  # Top-1
        B = A.size(0)
        correct = ((idx < B) & (idx == torch.arange(B, device=idx.device))).float().mean().item()
        print(f"[R@1:{phase}] in-batch top1={correct:.1%}")

def _print_norm_and_var(da):
    with torch.no_grad():
        mean_norms = {k: v.norm(dim=1).mean().item() for k, v in da.items()}
        x = torch.cat([v for v in da.values()], dim=1)
        var_batch = x.var(dim=0).mean().item()
        s_norms = " ".join([f"{k}:{mean_norms[k]:.3f}" for k in sorted(mean_norms)])
        print(f"[norm] {s_norms} | batch_var:{var_batch:.4f}")

def _print_grad_norm(net):
    total = 0.0
    for n, p in net.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.data
        total += float(g.norm().item())
    print(f"[grad_norm] total={total:.3f}")

# === CE/InfoNCE（a→p，带难度权重） ===================================
def _difficulty_weights(splits, w_easy=1.0, w_medium=0.8, w_hard=0.6, device=None, dtype=None):
    """
    splits: list[str]，支持 {'Easy','Medium','Hard'} 以及大小写变体和 'Tough'
    未识别标签按 easy 处理，避免静默崩。
    """
    mp = {
        "easy": w_easy, "medium": w_medium, "hard": w_hard,
        "e": w_easy, "m": w_medium, "h": w_hard,
        "tough": w_hard, "t": w_hard
    }
    w = []
    for s in splits:
        key = str(s).strip().lower()
        w.append(mp.get(key, w_easy))
    return torch.tensor(w, device=device, dtype=dtype)

def info_nce_ap_weighted(za, zp, splits, temperature=0.07,
                         w_easy=1.0, w_medium=0.8, w_hard=0.6):
    """
    只计算 a→p 的 Cross-Entropy；按难度加权（Easy=1.0, Medium=0.8, Hard=0.6）
    za, zp: (B, D)，内部做 L2 归一化；splits: list[str]（长度 B）
    """
    za = F.normalize(za, dim=1)
    zp = F.normalize(zp, dim=1)
    B = za.size(0)
    if B < 2:
        return za.new_tensor(0.0)
    labels = torch.arange(B, device=za.device)
    logits = (za @ zp.t()) / temperature  # 只 a -> p
    ce_per = F.cross_entropy(logits, labels, reduction="none")  # (B,)
    w = _difficulty_weights(splits, w_easy, w_medium, w_hard,
                            device=ce_per.device, dtype=ce_per.dtype)
    return (ce_per * w).mean()


def train(cfg):
    device = torch.device(cfg.device if cfg.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    print("Device:", device)

    # ----------------- 数据增强 -----------------
    tfm_rgb_clean = make_patch_tfm(cfg.crop, pretrained_backbone=True)  # （无噪声）
    tfm_rgb_noisy = make_patch_tfm_with_noise(
        cfg.crop, pretrained_backbone=True,
        jpeg_min=cfg.noise_jpeg_min, jpeg_max=cfg.noise_jpeg_max, jpeg_p=cfg.noise_jpeg_p,
        blur_sigma_min=cfg.noise_blur_sigma_min, blur_sigma_max=cfg.noise_blur_sigma_max, blur_p=cfg.noise_blur_p,
        gauss_min=cfg.noise_gauss_min, gauss_max=cfg.noise_gauss_max, gauss_p=cfg.noise_gauss_p,
    )
    tfm_hpatches = make_hpatches_tfm(cfg.crop)

    # ----------------- 数据集：TripletDS / NewPatch -----------------
    ds_triplet = TripletDS(cfg.patch_root, cfg.num_points, tfm_rgb_clean, cfg.intra_obj_neg)
    ds_newpatch = NewPatchDataset(cfg.newpatch_root, cfg.num_points, tfm_img=tfm_rgb_noisy)

    dl_triplet = DataLoader(ds_triplet, cfg.batch, shuffle=True, num_workers=4,
                             pin_memory=True, drop_last=True, worker_init_fn=_seed_worker)

    # NewPatch：分组批采样（K 个 fid × M 条/每 fid）
    K = max(1, cfg.batch // max(1, cfg.m_per_feature))
    if K * max(1, cfg.m_per_feature) != cfg.batch:
        print(f"[NewPatch] 调整 batch={cfg.batch} → {K*max(1,cfg.m_per_feature)} (K={K}, M={cfg.m_per_feature})")
    gb_sampler = GroupedBatchSampler(ds_newpatch, K=K, M=max(1, cfg.m_per_feature),
                                    drop_last=True, shuffle=True, seed=cfg.seed)
    dl_newpatch = DataLoader(ds_newpatch, batch_sampler=gb_sampler,
                             num_workers=4, pin_memory=True, worker_init_fn=_seed_worker)

    # ----------------- HPatches（anchor-only） -----------------
    dl_hpatches, dl_hpatches_val = None, None
    if cfg.no_hpatches:
        print("HPatches disabled.")
    else:
        if cfg.hpatches_root is None:
            raise ValueError("未指定 --hpatches_root，但未开启 --no_hpatches。")
        pair_kinds = {'illum': ('illum',), 'view': ('view',), 'both': ('illum', 'view')}[cfg.hp_pair_kinds]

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
        out_dim=cfg.out,
        pretrained=True,
        use_steerer=cfg.use_steerer,
        steerer_type=cfg.steerer_type,
        enable_3d_complementarity=False,
        patch_friendly_backbone=True,
    ).to(device)

    if torch.cuda.device_count() > 1:
        print("Using DataParallel on", torch.cuda.device_count(), "GPUs.")
        net = torch.nn.DataParallel(net)

    # ====== 新增：可选把 Self-TNet *.pt 加载进 2D 分支（最小改动） ======
    m = net.module if hasattr(net, 'module') else net
    if getattr(cfg, 'block2d_selftnet', None):
        try:
            m.block2d.load_selftnet_pt(cfg.block2d_selftnet, strict=False)
            print(f"[Block2D] Loaded Self-TNet: {cfg.block2d_selftnet}")
        except Exception as e:
            print("[Block2D] load_selftnet_pt failed:", e)

    # 分组学习率
    head_params, bb_params = [], []
    for n, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in n for k in ['backbone', 'img3d_backbone', 'block2d']):
            bb_params.append(p)
        else:
            head_params.append(p)

    opt = torch.optim.AdamW(
        [{'params': bb_params, 'lr': cfg.lr_backbone},
         {'params': head_params, 'lr': cfg.lr_head}],
        weight_decay=cfg.weight_decay
    )

    # === 学习率调度：per-group 余弦衰减到 10%（不互相“绑架” eta_min） ===
    def _cosine_factor(e, T, min_ratio=0.1):
        return min_ratio + 0.5*(1 - min_ratio)*(1 + math.cos(math.pi * e / T))

    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=[
            lambda e: _cosine_factor(e, cfg.epochs, 0.1),  # backbone
            lambda e: _cosine_factor(e, cfg.epochs, 0.1),  # head
        ]
    )

    # 损失
    focal_triplet = FocalTriplet(cfg.margin, cfg.gamma)
    batch_triplet = BatchFocalTriplet(cfg.margin, cfg.gamma, mode='pos')

    # 训练配置
    desc_types = [s.strip() for s in cfg.desc_types.split(',') if s.strip()]
    hp_types = [s.strip() for s in cfg.hp_desc_types.split(',') if s.strip()]
    ce_types = [s.strip() for s in cfg.ce_desc_types.split(',') if s.strip()]
    print("desc_types:", desc_types)
    print("hp_desc_types:", hp_types)
    print(f"ce_desc_types: {ce_types} | lambda_ce={cfg.lambda_ce} | tau={cfg.ce_temperature}")

    # steerer 热身/概率调度（修正：warmup 末轮到达终值）
    def _steerer_prob(epoch):
        W = cfg.steerer_warmup_epochs
        if W <= 1:
            return cfg.steerer_prob_end if epoch >= 1 else cfg.steerer_prob_start
        if epoch <= W:
            t = (epoch - 1) / (W - 1)
            return cfg.steerer_prob_start * (1 - t) + cfg.steerer_prob_end * t
        return cfg.steerer_prob_end

    def _sample_anchor_steerer(epoch):
        if not cfg.use_steerer:
            return None, 0, False
        prob = _steerer_prob(epoch)
        enable = (random.random() < prob)
        theta = float(torch.empty(1).uniform_(-np.pi, np.pi).item())
        power = random.randint(1, cfg.max_power)
        return theta, power, enable

    global_step = 0
    best_score = float('inf')  # 最佳模型判据：avg_trip + avg_ce（无权重求和）

    # ===================== 训练循环 =====================
    for ep in range(1, cfg.epochs + 1):
        net.train()
        total, steps = 0.0, 0

        # 逐 epoch 统计，用于"最佳模型"判据
        ep_trip_total = 0.0
        ep_trip_steps = 0  # Triplet 的平均
        ep_ce_total = 0.0
        ep_ce_steps = 0  # CE 的平均（只统计 NewPatch 有 CE 的批次）

        # ---------- (A) TripletDS / NewPatch ----------
        for phase, loader in [('Triplet', dl_triplet), ('NewPatch', dl_newpatch)]:
            for batch in tqdm(loader, desc=f"[Ep{ep}] {phase}", leave=False):
                if phase == 'NewPatch':
                    # ★ 显式解包，避免“魔法下标”静默错位
                    # 约定返回：(a, p, n, ap, pp, np_, a_idx, p_idx, n_idx, fid, split)
                    assert len(batch) >= 11, f"[{phase}] expect ≥11 fields, got {len(batch)}"
                    (a, p, n, ap, pp, np_, a_idx, p_idx, n_idx, fid, split) = batch
                    a, p, n, ap, pp, np_ = (a.to(device), p.to(device), n.to(device),
                                            ap.to(device), pp.to(device), np_.to(device))
                    fid = fid.to(device).long()  # (B,)
                else:
                    if len(batch) < 6:
                        print(f"[WARN] {phase} batch unpack error")
                        continue
                    a, p, n, ap, pp, np_ = [x.to(device) for x in batch[:6]]
                    fid, split = None, None  # Triplet 没有 fid/split

                opt.zero_grad(set_to_none=True)

                # --- steerer 前向：attnX → a/p/n 全部过；否则保持 anchor-only ---
                is_attn = str(cfg.steerer_type).startswith('attn')
                theta_a, power_a, enable_a = _sample_anchor_steerer(ep)

                if is_attn:
                    # 注意力 steerer 不用 theta/power；三者都 use_original_steerer=True
                    da = net(a, ap, theta=None, power=0, use_original_steerer=True)
                    dp = net(p, pp, theta=None, power=0, use_original_steerer=True)
                    dn = net(n, np_, theta=None, power=0, use_original_steerer=True)
                else:
                    # 维持你原来的 anchor-only 行为
                    da = net(
                        a, ap,
                        theta=(theta_a if enable_a else None),
                        power=(power_a if enable_a else 0),
                        use_original_steerer=(cfg.use_steerer and enable_a)
                    )
                    dp = net(p, pp, theta=None, power=0, use_original_steerer=False)
                    dn = net(n, np_, theta=None, power=0, use_original_steerer=False)

                # Triplet（对 desc_types 平均）
                if phase == 'NewPatch' and (fid is not None) and cfg.m_per_feature >= 2:
                    # 批量多 positive：使用 BatchFocalTriplet
                    loss_trip = sum(batch_triplet(da[t], dp[t], fid, dn=dn[t]) for t in desc_types) \
                                / max(1, len(desc_types))
                else:
                    # 基线：单 positive
                    loss_trip = sum(focal_triplet(da[t], dp[t], dn[t]) for t in desc_types) \
                                / max(1, len(desc_types))

                # Triplet 计入 epoch 统计
                ep_trip_total += float(loss_trip.item())
                ep_trip_steps += 1

                # --------- 3d_1 -> 3d_2 MSE 对齐（可按需关闭） ---------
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

                # === CE/InfoNCE：仅 NewPatch 上做（按难度加权；只 a→p） ===
                if phase == 'NewPatch' and split is not None:
                    ce_list = []
                    for t in ce_types:
                        ce_list.append(info_nce_ap_weighted(
                            da[t], dp[t], splits=split,
                            temperature=cfg.ce_temperature,
                            w_easy=cfg.ce_w_easy, w_medium=cfg.ce_w_medium, w_hard=cfg.ce_w_hard
                        ))
                    loss_ce = sum(ce_list) / max(1, len(ce_list))
                    ep_ce_total += float(loss_ce.item())
                    ep_ce_steps += 1
                else:
                    loss_ce = torch.tensor(0.0, device=a.device)

                # === 总损失：Triplet + 蒸馏 + λ_ce * CE ===
                loss = loss_trip + cfg.distill_w * loss_distill + cfg.lambda_ce * loss_ce

                loss.backward()

                # ---- 健康度统计 ----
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

                opt.step()
                total += float(loss.item())
                steps += 1
                global_step += 1

        # ---------- (B) HPatches（anchor-only；image-only 分支） ----------
        if (not cfg.no_hpatches) and (dl_hpatches is not None):
            for batch in tqdm(dl_hpatches, desc=f"[Ep{ep}] HPatches (train_part={cfg.hp_train_part})", leave=False):
                a, p, n = (x.to(device) for x in batch[:3])
                opt.zero_grad(set_to_none=True)
                theta_a, power_a, enable_a = _sample_anchor_steerer(ep)

                losses = []
                da_cache = None
                is_attn = str(cfg.steerer_type).startswith('attn')  # ← 新增判断
                for t in hp_types:
                    if is_attn:
                        da_t = net(a, desc_type=t, theta=None, power=0, use_original_steerer=True)
                        dp_t = net(p, desc_type=t, theta=None, power=0, use_original_steerer=True)
                        dn_t = net(n, desc_type=t, theta=None, power=0, use_original_steerer=True)
                    else:
                        da_t = net(a, desc_type=t,
                                   theta=(theta_a if enable_a else None),
                                   power=(power_a if enable_a else 0),
                                   use_original_steerer=(cfg.use_steerer and enable_a))
                        dp_t = net(p, desc_type=t, theta=None, power=0, use_original_steerer=False)
                        dn_t = net(n, desc_type=t, theta=None, power=0, use_original_steerer=False)
                    losses.append(focal_triplet(da_t, dp_t, dn_t))
                    if t == '2d':
                        da_cache = {'2d': da_t}
                        dp_cache = {'2d': dp_t}
                        dn_cache = {'2d': dn_t}

                loss = sum(losses) / max(1, len(losses))
                loss.backward()

                if da_cache is not None:
                    if global_step % cfg.stat_every == 0:
                        try:
                            _print_core_stats('HPatches', da_cache, dp_cache, dn_cache, cfg.margin)
                        except Exception:
                            pass
                    if global_step % cfg.r1_every == 0:
                        try:
                            _print_recall1('HPatches', da_cache, dp_cache, dn_cache)
                        except Exception:
                            pass

                opt.step()
                total += float(loss.item())
                steps += 1
                global_step += 1

        # ---------- (C) 轮次统计 ----------
        avg_total = total / max(1, steps)
        avg_trip = ep_trip_total / max(1, ep_trip_steps)
        avg_ce = ep_ce_total / max(1, ep_ce_steps) if ep_ce_steps > 0 else 0.0

        # 先打印“本轮实际使用的 LR”，再 step 到下一轮
        lr_bb = opt.param_groups[0]['lr']
        lr_hd = opt.param_groups[1]['lr']
        print(f"[Epoch {ep:03d}] avg_total={avg_total:.4f} | avg_trip={avg_trip:.4f} | "
              f"avg_ce(NewPatch)={avg_ce:.4f} | lr_bb={lr_bb:.2e} | lr_head={lr_hd:.2e}")
        sched.step()

        # ---------- steerer 投影（可选；DP 下用 net.module） ----------
        if project_steerers is not None and cfg.use_steerer:
            try:
                m = net.module if isinstance(net, torch.nn.DataParallel) else net
                project_steerers(m)
            except Exception:
                pass

        net.train()

        # ---------- (D) 保存最优（按 avg_trip + avg_ce） ----------
        score = avg_trip + avg_ce
        if score < best_score:
            best_score = score
            torch.save({
                'epoch': ep,
                'avg_total': avg_total,
                'avg_trip': avg_trip,
                'avg_ce': avg_ce,
                'best_score': score,
                'state_dict': net.state_dict(),
                'desc_types': desc_types,
                'hp_desc_types': hp_types,
                'ce_desc_types': ce_types,
                'steerer_cfg': {'use_steerer': cfg.use_steerer, 'steerer_type': cfg.steerer_type},
                'distill_w': cfg.distill_w,
                'lambda_ce': cfg.lambda_ce,
                'ce_tau': cfg.ce_temperature,
                'ce_w': (cfg.ce_w_easy, cfg.ce_w_medium, cfg.ce_w_hard),
                'time': datetime.datetime.now().isoformat(timespec='seconds')
            }, cfg.save)
            print(f"New best (trip+ce={score:.4f}) saved → {cfg.save}", flush=True)

        # ---------- (E) HPatches 定期验证（若可用） ----------
        if (not cfg.no_hpatches) and (dl_hpatches_val is not None) and (ep % cfg.hp_val_every == 0):
            net.eval()
            vtot, vsteps = 0.0, 0
            with torch.no_grad():
                for a, p, n in dl_hpatches_val:
                    a, p, n = (x.to(device) for x in (a, p, n))
                    theta_a, power_a, enable_a = _sample_anchor_steerer(ep)
                    vlosses = []
                    is_attn = str(cfg.steerer_type).startswith('attn')  # ← 新增判断
                    for t in hp_types:
                        if is_attn:
                            da = net(a, desc_type=t, theta=None, power=0, use_original_steerer=True)
                            dp = net(p, desc_type=t, theta=None, power=0, use_original_steerer=True)
                            dn = net(n, desc_type=t, theta=None, power=0, use_original_steerer=True)
                        else:
                            da = net(a, desc_type=t,
                                     theta=(theta_a if enable_a else None),
                                     power=(power_a if enable_a else 0),
                                     use_original_steerer=(cfg.use_steerer and enable_a))
                            dp = net(p, desc_type=t, theta=None, power=0, use_original_steerer=False)
                            dn = net(n, desc_type=t, theta=None, power=0, use_original_steerer=False)
                        vlosses.append(focal_triplet(da, dp, dn))
                    vtot += float(sum(vlosses) / max(1, len(vlosses)))
                    vsteps += 1
            print(f"     val_loss(HP:{cfg.hp_split_key}/{cfg.hp_val_part}) = {vtot / max(vsteps,1):.4f}")


# ===================== 参数 =====================
def parse_args():
    pa = argparse.ArgumentParser()
    pa.add_argument('--patch_root', required=True)
    pa.add_argument('--newpatch_root', required=True)
    pa.add_argument('--save', required=True)

    # HPatches
    pa.add_argument('--hpatches_root', required=False, default=None)
    pa.add_argument('--hp_splits_json', default='/home/chen/projects/hpatches-benchmark/tasks/splits/splits.json')
    pa.add_argument('--hp_split_key', choices=['illum','view','full','a','b','c'], default='full')
    pa.add_argument('--hp_pair_kinds', choices=['illum','view','both'], default='both',
                    help='用 test 训练通常建议 both（illum+view 全开）')
    pa.add_argument('--hp_desc_types', default='2d,3d_2,fused_2,concat_2',
                    help='HPatches 阶段优化的分支（image-only）')
    pa.add_argument('--hp_max_idx', type=int, default=50)
    pa.add_argument('--hp_val_every', type=int, default=2)
    pa.add_argument('--hp_train_part', choices=['test','train','both'], default='test')
    pa.add_argument('--hp_val_part', choices=['test','train','none'], default='none')

    # 训练超参
    pa.add_argument('--epochs', type=int, default=30)
    pa.add_argument('--batch', type=int, default=32)
    pa.add_argument('--m_per_feature', type=int, default=1,
                    help='NewPatch：同一 fid 在一个 batch 中采样的条数（≥2 可用多 positive）')
    pa.add_argument('--lr_backbone', type=float, default=1e-4)
    pa.add_argument('--lr_head', type=float, default=5e-4)
    pa.add_argument('--weight_decay', type=float, default=1e-4)
    pa.add_argument('--out', type=int, default=256)
    pa.add_argument('--margin', type=float, default=0.7)
    pa.add_argument('--gamma', type=float, default=3.0)
    pa.add_argument('--crop', type=int, default=64)
    pa.add_argument('--num_points', type=int, default=512)

    # Stage A/B 分支/steerer
    pa.add_argument('--desc_types', default='2d,3d_2,fused_2,concat_2,3d_1,fused_1,concat_1')
    pa.add_argument('--use_steerer', action='store_true')
    pa.add_argument('--steerer_type', choices=['discrete','continuous','attn1','attn2','attn3'], default='discrete')
    pa.add_argument('--max_power', type=int, default=3)

    # steerer 热身与可用概率
    pa.add_argument('--steerer_warmup_epochs', type=int, default=5)
    pa.add_argument('--steerer_prob_start', type=float, default=0.3)
    pa.add_argument('--steerer_prob_end', type=float, default=1.0)

    # 蒸馏（MSE 对齐的权重；置 0 可关闭）
    pa.add_argument('--distill_w', type=float, default=0.2)

    # 设备
    pa.add_argument('--device', choices=['cpu', 'cuda'], default=None)
    pa.add_argument('--seed', type=int, default=42)

    # HPatches 折选择（快捷开关）
    pa.add_argument('--hp_fold', type=int, default=0,
                    help='0=禁用HPatches；1/2/3=可用A/B/C；覆盖 --hp_split_key 与 --no_hpatches')
    pa.add_argument('--no_hpatches', action='store_true', help='禁用 HPatches 阶段')

    # TripletDS 负样本策略
    pa.add_argument('--intra_obj_neg', action='store_true', help='TripletDS 在同物体内取负样本')

    # 打印/监控频率
    pa.add_argument('--stat_every', type=int, default=50)
    pa.add_argument('--r1_every', type=int, default=100)

    # 噪声增强参数（默认温和）
    pa.add_argument('--noise_jpeg_min', type=int, default=50)
    pa.add_argument('--noise_jpeg_max', type=int, default=95)
    pa.add_argument('--noise_jpeg_p', type=float, default=0.3)

    pa.add_argument('--noise_blur_sigma_min', type=float, default=0.1)
    pa.add_argument('--noise_blur_sigma_max', type=float, default=1.0)
    pa.add_argument('--noise_blur_p', type=float, default=0.2)

    pa.add_argument('--noise_gauss_min', type=float, default=0.0)
    pa.add_argument('--noise_gauss_max', type=float, default=0.03)
    pa.add_argument('--noise_gauss_p', type=float, default=0.5)

    # === CE/InfoNCE 参数（只 a→p） ===
    pa.add_argument('--lambda_ce', type=float, default=1.0, help='CE 在总损失中的权重')
    pa.add_argument('--ce_temperature', type=float, default=0.07, help='CE 温度 τ')
    pa.add_argument('--ce_desc_types', default='2d', help='做 CE 的分支列表，逗号分隔，例如 2d,fused_2')
    pa.add_argument('--ce_w_easy', type=float, default=1.0)
    pa.add_argument('--ce_w_medium', type=float, default=0.8)
    pa.add_argument('--ce_w_hard', type=float, default=0.6)

    # ===== 新增：2D 分支的 Self-TNet 预权重路径（可选） =====
    pa.add_argument('--block2d_selftnet', type=str, default=None,
                    help='path to Self-TNet *.pt for the 2D branch')

    cfg = pa.parse_args()

    # 兼容 hp_fold 快捷配置
    if cfg.hp_fold != 0:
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

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    return cfg


if __name__ == "__main__":
    cfg = parse_args()
    train(cfg)
    print(f"\nTraining finished. Best model saved to {cfg.save}")
