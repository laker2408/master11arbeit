#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Training script for HardNet with Focal Triplet Loss and AttentionSteerer support
"""
from pathlib import Path
import sys

# 设置路径：train/ 的上一级就是项目根
THIS = Path(__file__).resolve()
ROOT = THIS.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import os
import json
import argparse
import random
import numpy as np
from datetime import datetime
from typing import Dict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# Import your modules
from models.blocks2d import Block2D
from losses.focal_triplet import FocalTriplet, BatchFocalTriplet
from datasets.newpatch_dataset import NewPatchDataset


def set_seed(seed: int):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_lr(optimizer):
    """Get current learning rate"""
    for param_group in optimizer.param_groups:
        return param_group['lr']


class Trainer:
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Create output directories
        self.exp_dir = Path(args.exp_dir) / f"{args.exp_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = self.exp_dir / 'checkpoints'
        self.ckpt_dir.mkdir(exist_ok=True)

        # Save config
        with open(self.exp_dir / 'config.json', 'w') as f:
            json.dump(vars(args), f, indent=2)

        # Initialize tensorboard
        self.writer = SummaryWriter(self.exp_dir / 'tensorboard')

        # Initialize model with AttentionSteerer support
        self.model = Block2D(
            use_steerer=args.use_steerer,
            steerer_type=args.steerer_type
        ).to(self.device)

        print(f"Model initialized on {self.device}")
        if args.use_steerer:
            print(f"Using AttentionSteerer: {args.steerer_type}")

        # === NEW: 仅加载预训练模型权重（不恢复优化器/调度器） ===
        if args.pretrained:
            print(f"Loading pretrained weights from: {args.pretrained}")
            sd = torch.load(args.pretrained, map_location='cpu')
            # 兼容打包格式
            if isinstance(sd, dict) and 'state_dict' in sd:
                sd = sd['state_dict']
            # 去掉 DataParallel 前缀
            if isinstance(sd, dict):
                sd = {k.replace('module.', ''): v for k, v in sd.items()}
                missing, unexpected = self.model.load_state_dict(sd, strict=False)
                print(f"Loaded (strict=False). Missing keys: {len(missing)}, Unexpected: {len(unexpected)}")
            else:
                # 直接是 state_dict
                missing, unexpected = self.model.load_state_dict(sd, strict=False)
                print(f"Loaded (strict=False). Missing keys: {len(missing)}, Unexpected: {len(unexpected)}")

        # Multi-GPU support
        if torch.cuda.device_count() > 1 and args.multi_gpu:
            self.model = nn.DataParallel(self.model)
            print(f"Using {torch.cuda.device_count()} GPUs")

        # Initialize loss
        if args.loss_type == 'focal':
            self.criterion = FocalTriplet(
                margin=args.margin,
                gamma=args.gamma,
                tau=args.tau,
                squared=args.squared,
                mode=args.focal_mode
            )
        elif args.loss_type == 'batch_focal':
            self.criterion = BatchFocalTriplet(
                margin=args.margin,
                gamma=args.gamma,
                tau=args.tau,
                squared=args.squared,
                mode=args.focal_mode
            )
        else:
            raise ValueError(f"Unknown loss type: {args.loss_type}")

        # Initialize optimizer (支持 steerer 独立学习率)
        if args.use_steerer and args.steerer_lr is not None:
            if hasattr(self.model, 'module'):  # DataParallel case
                param_groups = [
                    {'params': self.model.module.get_feature_params(), 'lr': args.lr},
                    {'params': self.model.module.get_steerer_params(), 'lr': args.steerer_lr}
                ]
            else:
                param_groups = [
                    {'params': self.model.get_feature_params(), 'lr': args.lr},
                    {'params': self.model.get_steerer_params(), 'lr': args.steerer_lr}
                ]
            if args.optimizer == 'adam':
                self.optimizer = optim.Adam(param_groups, weight_decay=args.weight_decay)
            elif args.optimizer == 'sgd':
                self.optimizer = optim.SGD(param_groups, momentum=0.9, weight_decay=args.weight_decay)
            else:
                raise ValueError(f"Unknown optimizer: {args.optimizer}")
        else:
            if args.optimizer == 'adam':
                self.optimizer = optim.Adam(
                    self.model.parameters(),
                    lr=args.lr,
                    weight_decay=args.weight_decay
                )
            elif args.optimizer == 'sgd':
                self.optimizer = optim.SGD(
                    self.model.parameters(),
                    lr=args.lr,
                    momentum=0.9,
                    weight_decay=args.weight_decay
                )
            else:
                raise ValueError(f"Unknown optimizer: {args.optimizer}")

        # Initialize scheduler
        if args.scheduler == 'step':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=args.step_size,
                gamma=args.lr_gamma
            )
        elif args.scheduler == 'cosine':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=args.epochs
            )
        elif args.scheduler == 'plateau':
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=args.lr_gamma,
                patience=args.patience,
                verbose=True
            )
        else:
            self.scheduler = None

        # Mixed precision training
        self.scaler = GradScaler() if args.amp else None

        # Load checkpoint if provided (完整恢复)
        self.start_epoch = 0
        if args.resume:
            self.load_checkpoint(args.resume)

        # Initialize datasets
        self.train_dataset = NewPatchDataset(
            root=args.data_root,
            N=args.num_points,
            seed=args.seed,
            neg_same_split=args.neg_same_split,
            hard_negative=args.hard_negative,
            hard_topk=args.hard_topk
        )

        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True,
            drop_last=True
        )

        # Validation dataset (if provided)
        if args.val_root:
            self.val_dataset = NewPatchDataset(
                root=args.val_root,
                N=args.num_points,
                seed=args.seed + 1,
                neg_same_split=args.neg_same_split,
                hard_negative=False  # No hard mining during validation
            )
            self.val_loader = DataLoader(
                self.val_dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=True
            )
        else:
            self.val_loader = None

        print(f"Train samples: {len(self.train_dataset)}")
        if self.val_loader:
            print(f"Val samples: {len(self.val_dataset)}")

    def train_epoch(self, epoch: int) -> Dict:
        """Train for one epoch"""
        self.model.train()

        losses = []
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.args.epochs}")

        for batch_idx, batch in enumerate(pbar):
            # Unpack batch
            a_i, p_i, n_i, a_p, p_p, n_p, a_has, p_has, n_has, fid, split = batch

            # Move to device
            a_i = a_i.to(self.device)
            p_i = p_i.to(self.device)
            n_i = n_i.to(self.device)
            fid = fid.to(self.device)

            # Zero gradients
            self.optimizer.zero_grad()

            # Forward pass with mixed precision
            if self.args.amp and self.scaler is not None:
                with torch.amp.autocast('cuda'):
                    # Forward pass with or without AttentionSteerer
                    if self.args.use_steerer:
                        # 互为配对（你现有逻辑）
                        a_feat = self.model(a_i, p_i, use_steerer=True)
                        p_feat = self.model(p_i, a_i, use_steerer=True)
                        if self.args.steerer_for_negative:
                            n_feat = self.model(n_i, a_i, use_steerer=True)
                        else:
                            n_feat = self.model(n_i, use_steerer=False)
                    else:
                        a_feat = self.model(a_i)
                        p_feat = self.model(p_i)
                        n_feat = self.model(n_i)

                    # Compute loss
                    if self.args.loss_type == 'focal':
                        loss = self.criterion(a_feat, p_feat, n_feat)
                    else:  # batch_focal
                        loss = self.criterion(a_feat, p_feat, fid, n_feat)

                # Backward pass
                self.scaler.scale(loss).backward()

                # Gradient clipping
                if self.args.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)

                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                # Standard forward pass (no AMP)
                if self.args.use_steerer:
                    a_feat = self.model(a_i, p_i, use_steerer=True)
                    p_feat = self.model(p_i, a_i, use_steerer=True)
                    if self.args.steerer_for_negative:
                        n_feat = self.model(n_i, a_i, use_steerer=True)
                    else:
                        n_feat = self.model(n_i, use_steerer=False)
                else:
                    a_feat = self.model(a_i)
                    p_feat = self.model(p_i)
                    n_feat = self.model(n_i)

                # Compute loss
                if self.args.loss_type == 'focal':
                    loss = self.criterion(a_feat, p_feat, n_feat)
                else:  # batch_focal
                    loss = self.criterion(a_feat, p_feat, fid, n_feat)

                # Backward pass
                loss.backward()

                # Gradient clipping
                if self.args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.grad_clip)

                self.optimizer.step()

            # Record loss
            losses.append(loss.item())

            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'avg_loss': f"{np.mean(losses):.4f}",
                'lr': f"{get_lr(self.optimizer):.6f}"
            })

            # Log to tensorboard
            global_step = epoch * len(self.train_loader) + batch_idx
            if batch_idx % self.args.log_interval == 0:
                self.writer.add_scalar('train/loss', loss.item(), global_step)
                self.writer.add_scalar('train/lr', get_lr(self.optimizer), global_step)

                # Log distance statistics
                with torch.no_grad():
                    d_ap = torch.norm(a_feat - p_feat, p=2, dim=1).mean()
                    d_an = torch.norm(a_feat - n_feat, p=2, dim=1).mean()
                    self.writer.add_scalar('train/d_ap', d_ap.item(), global_step)
                    self.writer.add_scalar('train/d_an', d_an.item(), global_step)
                    self.writer.add_scalar('train/d_diff', (d_an - d_ap).item(), global_step)

        return {'loss': np.mean(losses)}

    def validate(self, epoch: int) -> Dict:
        """Validate the model"""
        if self.val_loader is None:
            return {}

        self.model.eval()
        losses = []
        d_aps = []
        d_ans = []

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                # Unpack batch
                a_i, p_i, n_i, a_p, p_p, n_p, a_has, p_has, n_has, fid, split = batch

                # Move to device
                a_i = a_i.to(self.device)
                p_i = p_i.to(self.device)
                n_i = n_i.to(self.device)
                fid = fid.to(self.device)

                # Forward pass
                if self.args.use_steerer and self.args.steerer_in_val:
                    a_feat = self.model(a_i, p_i, use_steerer=True)
                    p_feat = self.model(p_i, a_i, use_steerer=True)
                    if self.args.steerer_for_negative:
                        n_feat = self.model(n_i, a_i, use_steerer=True)
                    else:
                        n_feat = self.model(n_i, use_steerer=False)
                else:
                    a_feat = self.model(a_i, use_steerer=False)
                    p_feat = self.model(p_i, use_steerer=False)
                    n_feat = self.model(n_i, use_steerer=False)

                # Compute loss
                if self.args.loss_type == 'focal':
                    loss = self.criterion(a_feat, p_feat, n_feat)
                else:  # batch_focal
                    loss = self.criterion(a_feat, p_feat, fid, n_feat)

                losses.append(loss.item())

                # Compute distances
                d_ap = torch.norm(a_feat - p_feat, p=2, dim=1)
                d_an = torch.norm(a_feat - n_feat, p=2, dim=1)
                d_aps.extend(d_ap.cpu().numpy())
                d_ans.extend(d_an.cpu().numpy())

        # Compute metrics
        val_loss = np.mean(losses)
        d_ap_mean = np.mean(d_aps)
        d_an_mean = np.mean(d_ans)

        # Compute accuracy (percentage where d_ap < d_an)
        accuracy = np.mean(np.array(d_aps) < np.array(d_ans)) * 100

        # Log to tensorboard
        self.writer.add_scalar('val/loss', val_loss, epoch)
        self.writer.add_scalar('val/d_ap', d_ap_mean, epoch)
        self.writer.add_scalar('val/d_an', d_an_mean, epoch)
        self.writer.add_scalar('val/accuracy', accuracy, epoch)

        print(f"Validation - Loss: {val_loss:.4f}, d_ap: {d_ap_mean:.4f}, "
              f"d_an: {d_an_mean:.4f}, Acc: {accuracy:.2f}%")

        return {
            'loss': val_loss,
            'd_ap': d_ap_mean,
            'd_an': d_an_mean,
            'accuracy': accuracy
        }

    def save_checkpoint(self, epoch: int, metrics: Dict, is_best: bool = False):
        """Save model checkpoint"""
        ckpt = {
            'epoch': epoch,
            'model_state_dict': self.model.module.state_dict() if hasattr(self.model, 'module') else self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'metrics': metrics,
            'args': vars(self.args)
        }

        # Save regular checkpoint
        if epoch % self.args.save_interval == 0:
            path = self.ckpt_dir / f'checkpoint_epoch_{epoch}.pth'
            torch.save(ckpt, path)
            print(f"Saved checkpoint: {path}")

        # Save best checkpoint
        if is_best:
            path = self.ckpt_dir / 'best_model.pth'
            torch.save(ckpt, path)
            print(f"Saved best model: {path}")

        # Save latest checkpoint (for resume)
        path = self.ckpt_dir / 'latest.pth'
        torch.save(ckpt, path)

    def load_checkpoint(self, path: str):
        """Load model checkpoint"""
        ckpt = torch.load(path, map_location=self.device)

        if hasattr(self.model, 'module'):
            self.model.module.load_state_dict(ckpt['model_state_dict'])
        else:
            self.model.load_state_dict(ckpt['model_state_dict'])

        self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])

        if self.scheduler and ckpt.get('scheduler_state_dict'):
            self.scheduler.load_state_dict(ckpt['scheduler_state_dict'])

        self.start_epoch = ckpt['epoch'] + 1
        print(f"Loaded checkpoint from epoch {ckpt['epoch']}")

    def train(self):
        """Main training loop"""
        best_loss = float('inf')

        for epoch in range(self.start_epoch, self.args.epochs):
            print(f"\n{'='*50}")
            print(f"Epoch {epoch}/{self.args.epochs} - LR: {get_lr(self.optimizer):.6f}")
            if self.args.use_steerer and self.args.steerer_lr is not None:
                try:
                    print(f"Steerer LR: {self.optimizer.param_groups[1]['lr']:.6f}")
                except Exception:
                    pass
            print(f"{'='*50}")

            # Training
            train_metrics = self.train_epoch(epoch)
            print(f"Train Loss: {train_metrics['loss']:.4f}")

            # Validation
            val_metrics = self.validate(epoch)

            # Update scheduler
            if self.scheduler:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics.get('loss', train_metrics['loss']))
                else:
                    self.scheduler.step()

            # Save checkpoint
            is_best = False
            if val_metrics:
                is_best = val_metrics['loss'] < best_loss
                if is_best:
                    best_loss = val_metrics['loss']

            metrics = {**train_metrics, **val_metrics}
            self.save_checkpoint(epoch, metrics, is_best)

        print("\nTraining completed!")
        print(f"Results saved to: {self.exp_dir}")
        self.writer.close()


def main():
    parser = argparse.ArgumentParser(description='Train HardNet with Focal Triplet Loss and AttentionSteerer')

    # Data arguments
    parser.add_argument('--data_root', type=str, required=True, help='Path to training dataset root')
    parser.add_argument('--val_root', type=str, default=None, help='Path to validation dataset root')
    parser.add_argument('--num_points', type=int, default=512, help='Number of points in point cloud')

    # Model arguments
    parser.add_argument('--loss_type', type=str, default='focal', choices=['focal', 'batch_focal'], help='Type of loss to use')

    # AttentionSteerer arguments
    parser.add_argument('--use_steerer', action='store_true', help='Use AttentionSteerer in the model')
    parser.add_argument('--steerer_type', type=str, default='attn1', choices=['attn1', 'attn2', 'attn3'], help='Type of AttentionSteerer to use')
    parser.add_argument('--steerer_lr', type=float, default=None, help='Separate learning rate for steerer (if None, use same as model)')
    parser.add_argument('--steerer_for_negative', action='store_true', help='Also apply steerer for negative samples')
    parser.add_argument('--steerer_in_val', action='store_true', help='Use steerer during validation')

    # NEW: pretrained weights (model-only)
    parser.add_argument('--pretrained', type=str, default=None,
                        help='Path to a model-only checkpoint (state_dict) to initialize weights')

    # Loss arguments
    parser.add_argument('--margin', type=float, default=0.4, help='Triplet loss margin')
    parser.add_argument('--gamma', type=float, default=4.0, help='Focal weight gamma')
    parser.add_argument('--tau', type=float, default=0.5, help='Focal weight temperature')
    parser.add_argument('--squared', action='store_true', help='Use squared Euclidean distance')
    parser.add_argument('--focal_mode', type=str, default='pos', choices=['pos', 'raw'], help='Focal weight mode')

    # Dataset arguments
    parser.add_argument('--neg_same_split', action='store_true', help='Sample negatives from same difficulty split')
    parser.add_argument('--hard_negative', action='store_true', help='Use hard negative mining')
    parser.add_argument('--hard_topk', type=int, default=5, help='Top-k for hard negative selection')

    # Training arguments
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'sgd'], help='Optimizer')
    parser.add_argument('--scheduler', type=str, default='step', choices=['none', 'step', 'cosine', 'plateau'], help='Learning rate scheduler')
    parser.add_argument('--step_size', type=int, default=30, help='Step size for StepLR scheduler')
    parser.add_argument('--lr_gamma', type=float, default=0.1, help='LR decay factor')
    parser.add_argument('--patience', type=int, default=10, help='Patience for ReduceLROnPlateau')
    parser.add_argument('--grad_clip', type=float, default=0, help='Gradient clipping (0 = no clipping)')

    # System arguments
    parser.add_argument('--num_workers', type=int, default=4, help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--amp', action='store_true', help='Use automatic mixed precision')
    parser.add_argument('--multi_gpu', action='store_true', help='Use multiple GPUs if available')

    # Experiment arguments
    parser.add_argument('--exp_name', type=str, default='hardnet_focal', help='Experiment name')
    parser.add_argument('--exp_dir', type=str, default='experiments', help='Experiment directory')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--log_interval', type=int, default=10, help='Logging interval (batches)')
    parser.add_argument('--save_interval', type=int, default=10, help='Checkpoint saving interval (epochs)')

    args = parser.parse_args()

    # Set random seed
    set_seed(args.seed)

    # Create trainer and start training
    trainer = Trainer(args)
    trainer.train()


if __name__ == '__main__':
    main()
