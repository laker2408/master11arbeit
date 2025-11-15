import os
import argparse
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader
from collections import OrderedDict

# 项目内模块
from models.blocks2d import HardNet
from models.steerer import AttentionSteerer1, AttentionSteerer2, AttentionSteerer3
from datasets.gazebo import GazeboBeforeAfterPairs
from losses.hardnet_losses import loss_HardNet


# -------------------------
# 预训练权重加载（支持跳过）
# -------------------------
def load_pretrained(model: torch.nn.Module, ckpt_path: str, strict: bool = True) -> int:
    # 允许从零训练：None / "" / "none" / "null"
    if ckpt_path is None or str(ckpt_path).strip().lower() in ("", "none", "null"):
        print("[Info] Training from scratch (no checkpoint loaded).")
        return 0

    print(f"[Info] 加载预训练权重：{ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)

    new_state = OrderedDict()
    for k, v in state.items():
        new_state[k.replace("module.", "")] = v

    model.load_state_dict(new_state, strict=strict)
    print("[Info] 预训练权重加载完成。")
    return ckpt.get("epoch", 0)


# -------------------------
# 随机种子
# -------------------------
def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# -------------------------
# 轻量正交正则
# -------------------------
def orthogonal_regularizer(generator: torch.Tensor, weight: float = 0.0) -> torch.Tensor:
    if weight <= 0.0:
        # 返回参与图的 0（避免 .backward() 报错）
        return torch.tensor(0.0, device=generator.device if torch.is_tensor(generator) else "cpu")

    dim = generator.size(0)
    I = torch.eye(dim, device=generator.device)
    gram = generator.t() @ generator
    reg = torch.mean((gram - I) ** 2)
    return weight * reg


# -------------------------
# 参数解析
# -------------------------
def parse_args():
    ap = argparse.ArgumentParser(description="HardNet++ 训练（可选 Steerer / 可选 Focal Triplet）")
    ap.add_argument("--data-root", type=str, required=True, help="GazeboRotationPatch 根目录")
    ap.add_argument("--ckpt", type=str, default=None, help="HardNet++ 预训练权重路径（可选；不填或 none 则从零）")
    ap.add_argument("--out-dir", type=str, default="./checkpoints_hardnetpp", help="模型保存目录")
    ap.add_argument("--batch-size", type=int, default=256, help="批大小")
    ap.add_argument("--epochs", type=int, default=10, help="训练轮数")
    ap.add_argument("--seed", type=int, default=0, help="随机种子")
    ap.add_argument("--device", type=str, default="cuda", help="设备：cuda 或 cpu")
    ap.add_argument("--num-workers", type=int, default=4, help="DataLoader 线程数")
    ap.add_argument("--freeze-epochs", type=int, default=1, help="仅在使用 steerer 时生效：前几轮冻结 HardNet")
    ap.add_argument("--lr-model", type=float, default=1e-5, help="HardNet 学习率（解冻后生效）")
    ap.add_argument("--lr-steerer", type=float, default=1e-4, help="Steerer 学习率")
    ap.add_argument("--weight-decay", type=float, default=1e-4, help="权重衰减")
    ap.add_argument("--grad-clip", type=float, default=1.0, help="梯度裁剪（0 关闭）")
    ap.add_argument("--ortho-reg", type=float, default=0.0, help="正交正则权重（建议 1e-4~1e-3）")

    # Steerer / baseline 选择
    ap.add_argument("--att", type=int, choices=[1, 2, 3], default=3, help="选择 AttentionSteerer 版本：1/2/3")
    ap.add_argument("--baseline", action="store_true", help="纯 HardNet++（不使用 steerer）")

    # 🔥 新增：损失相关
    ap.add_argument("--loss-type", type=str, default="triplet_margin",
                    choices=["triplet_margin", "softmax", "contrastive", "focal_triplet_weighted"],
                    help="选择损失函数")
    ap.add_argument("--margin", type=float, default=1.0, help="triplet/focal 的 margin")
    ap.add_argument("--gamma", type=float, default=5.0, help="focal_triplet_weighted 的 γ")
    ap.add_argument("--batch-reduce", type=str, default="min",
                    choices=["min", "average", "random"], help="批内负样聚合策略")
    ap.add_argument("--no-anchor-swap", action="store_true", help="禁用 anchor swap（默认启用）")

    return ap.parse_args()


# -------------------------
# 主训练
# -------------------------
def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # 数据
    train_ds = GazeboBeforeAfterPairs(root=args.data_root, augment=True)
    train_ld = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),  # 仅 CUDA 下启用
        drop_last=True,
    )

    # 模型
    model = HardNet().to(device)
    _ = load_pretrained(model, args.ckpt, strict=True)

    # 选择 steerer
    if args.baseline:
        print("[Info] 使用纯 HardNet++（无 steerer）。")
        steerer = torch.nn.Identity().to(device)  # 恒等映射
        use_steerer = False
    else:
        # 在目标设备上做 QR，避免设备不一致
        G = torch.randn(128, 128, device=device)
        q, _ = torch.linalg.qr(G)
        if args.att == 1:
            steerer = AttentionSteerer1(dim=128, generator=q).to(device)
        elif args.att == 2:
            steerer = AttentionSteerer2(dim=128, generator=q).to(device)
        else:
            steerer = AttentionSteerer3(dim=128, generator=q).to(device)
        print(f"[Info] 使用 steerer: att{args.att}")
        use_steerer = True

    # 冻结策略（仅在使用 steerer 且 freeze-epochs > 0 时冻结 HardNet）
    for p in model.parameters():
        p.requires_grad = not (use_steerer and args.freeze_epochs > 0)

    # 优化器
    if use_steerer and args.freeze_epochs > 0:
        optimizer = optim.Adam(
            [
                {"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr_model},
                {"params": steerer.parameters(), "lr": args.lr_steerer},
            ],
            weight_decay=args.weight_decay,
        )
    else:
        # baseline 或无冻结：直接联合训练
        param_groups = [{"params": model.parameters(), "lr": args.lr_model}]
        if use_steerer:
            param_groups.append({"params": steerer.parameters(), "lr": args.lr_steerer})
        optimizer = optim.Adam(param_groups, weight_decay=args.weight_decay)

    model.train()
    steerer.train()
    global_step = 0

    # best 追踪
    best_loss = float('inf')

    print(f"[Info] loss_type={args.loss_type} | margin={args.margin} | gamma={args.gamma} | "
          f"batch_reduce={args.batch_reduce} | anchor_swap={not args.no_anchor_swap}")

    # 训练循环
    for epoch in range(1, args.epochs + 1):
        epoch_loss_sum = 0.0
        epoch_steps = 0

        # 解冻时机
        if use_steerer and args.freeze_epochs > 0 and epoch == args.freeze_epochs + 1:
            for p in model.parameters():
                p.requires_grad = True
            optimizer = optim.Adam(
                [
                    {"params": model.parameters(), "lr": args.lr_model},
                    {"params": steerer.parameters(), "lr": args.lr_steerer},
                ],
                weight_decay=args.weight_decay,
            )
            print(f"[Info] 第 {epoch} 轮开始解冻 HardNet（lr_model={args.lr_model}）。")

        for a, p in train_ld:
            a = a.to(device, non_blocking=True)
            p = p.to(device, non_blocking=True)

            # HardNet 前向
            fa = model(a)  # (B,128)
            fp = model(p)  # (B,128)

            # steerer（baseline 情况是恒等映射）
            fa_s = F.normalize(steerer(fa), dim=-1)
            fp_s = F.normalize(steerer(fp), dim=-1)

            # Hardest-in-batch Triplet / Focal Triplet Weighted
            loss = loss_HardNet(
                fa_s, fp_s,
                anchor_swap=not args.no_anchor_swap,
                margin=args.margin,
                batch_reduce=args.batch_reduce,
                loss_type=args.loss_type,
                gamma=args.gamma
            )

            # 正交正则
            if use_steerer and hasattr(steerer, "generator"):
                loss = loss + orthogonal_regularizer(steerer.generator, weight=args.ortho_reg)

            # 反向
            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            if args.grad_clip > 0:
                params = list(model.parameters())
                if use_steerer:
                    params += list(steerer.parameters())
                torch.nn.utils.clip_grad_norm_(params, max_norm=args.grad_clip)

            optimizer.step()

            if global_step % 50 == 0:
                print(f"[Epoch {epoch:02d}] step {global_step:06d} | loss = {loss.item():.6f}")

            epoch_loss_sum += float(loss.item())
            epoch_steps += 1
            global_step += 1

        # 本 epoch 平均训练损失
        epoch_loss = epoch_loss_sum / max(epoch_steps, 1)
        print(f"[Epoch {epoch:02d}] avg_train_loss = {epoch_loss:.6f}")

        # 保存模型（每个 epoch 都存）
        fname = f"hardnetpp{'_steerer' if use_steerer else ''}_epoch{epoch}.pth"
        save_path = os.path.join(args.out_dir, fname)
        to_save = {"epoch": epoch, "state_dict": model.state_dict()}
        if use_steerer:
            to_save["steerer"] = steerer.state_dict()
        torch.save(to_save, save_path)
        print(f"[Info] 已保存：{save_path}")

        # 维护 best（按 avg_train_loss）
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_path = os.path.join(args.out_dir, f"best{'_steerer' if use_steerer else ''}.pth")
            torch.save(to_save, best_path)
            print(f"[Info] 🎯 更新 BEST（avg_train_loss={best_loss:.6f}）：{best_path}")

            # （可选）同时维护一个 latest 软链接/副本
            latest_path = os.path.join(args.out_dir, f"latest{'_steerer' if use_steerer else ''}.pth")
            try:
                if os.path.islink(latest_path) or os.path.exists(latest_path):
                    os.remove(latest_path)
                os.symlink(best_path, latest_path)
            except Exception:
                import shutil
                shutil.copyfile(best_path, latest_path)

    print("[Done] 训练结束。")


# -------------------------
# 程序入口
# -------------------------
if __name__ == "__main__":
    main()
