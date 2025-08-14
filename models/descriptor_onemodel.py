# models/descriptor_onemodel.py
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights

# ---------- 自家模块 ----------
from .pointnet_encoder import PointNetPPEncoder
from .image3d_encoder  import Image3DEncoderViT
from .steerer          import (
    DiscreteSteerer, ContinuousSteerer,
    AttentionSteerer1, AttentionSteerer2, AttentionSteerer3
)

__all__ = ['MultiDescriptor']


# ---------- 初始化工具 ----------
def _orth_init(dim: int) -> torch.Tensor:
    # 正交初始化（det > 0）
    q, _ = torch.linalg.qr(torch.randn(dim, dim))
    if torch.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q

def _skew_init(dim: int, normalize_spectral: bool = True) -> torch.Tensor:
    # 斜对称初始化（||A||_2 ≈ 1，theta 的尺度更可控）
    b = torch.randn(dim, dim)
    a = 0.5 * (b - b.T)
    if normalize_spectral:
        try:
            s = torch.linalg.matrix_norm(a, 2)
        except Exception:
            s = torch.linalg.svdvals(a)[0]
        a = a / (float(s) + 1e-6)
    return a


class MultiDescriptor(nn.Module):
    def __init__(
        self,
        out_dim: int = 256,
        pretrained: bool = True,
        *,
        # --- steerer（五选一，且只会应用这一种） ---
        use_steerer: bool = False,
        steerer_type: str = 'discrete',   # discrete | continuous | attn1 | attn2 | attn3
        # --- 兼容旧参：保持接口，但 3d_2 不再使用 3D 引导 ---
        enable_3d_complementarity: bool = False,
        # patch 友好：更细特征图
        patch_friendly_backbone: bool = True,
    ):
        """
        说明：
          - 3d_1：点云编码（PointNet++），需要 pts
          - 3d_2：图像编码（Image3DEncoderViT），**不**使用点云引导
        """
        super().__init__()

        # ─────────────── 2D CNN backbone ───────────────
        res = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        if patch_friendly_backbone:
            # 经典 patch trick：conv1 3x3/stride=1，无 maxpool
            res.conv1   = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            res.maxpool = nn.Identity()
        self.backbone = nn.Sequential(*list(res.children())[:-2])  # -> (B,512,H',W')
        self.pool     = nn.AdaptiveAvgPool2d(1)
        self.fc2d     = nn.Sequential(
            nn.Linear(512, 512), nn.ReLU(True), nn.Linear(512, out_dim)
        )

        # ─────────────── 3D 分支 ───────────────
        self.pc_net    = PointNetPPEncoder(out_dim)          # 3d_1：需要 pts
        self.img3d_net = Image3DEncoderViT(                  # 3d_2：仅图像
            out_dim,
            pretrained=pretrained,
            checkpoint_path=None,
            freeze_layers=8,
            use_pointcloud_guidance=False   # ✅ 固定为 False：不吃点云
        )
        # 为兼容旧接口仍保留属性，但固定为 False
        self.enable_3d_complementarity = False

        # ─────────────── fuser / concat 层 ───────────────
        self.fuser1 = nn.Sequential(nn.Linear(out_dim*2, 512),
                                    nn.ReLU(True), nn.Linear(512, out_dim))
        self.fuser2 = nn.Sequential(nn.Linear(out_dim*2, 512),
                                    nn.ReLU(True), nn.Linear(512, out_dim))
        # concat 先降回 out_dim 再 L2Norm，更好训
        self.proj_concat1 = nn.Linear(out_dim*2, out_dim, bias=False)
        self.proj_concat2 = nn.Linear(out_dim*2, out_dim, bias=False)

        names = ['2d', '3d_1', '3d_2', 'fused_1', 'fused_2', 'concat_1', 'concat_2']

        # ─────────────── 单一 Steerer 系统（五选一） ───────────────
        self.use_steerer = use_steerer
        self.steerers    = None
        if use_steerer:
            self.steerers = nn.ModuleDict()
            for n in names:
                # ★ 关键：所有分支（含 concat_*）进入 steerer 前的维度都是 out_dim
                dim = out_dim
                if steerer_type == 'discrete':
                    G = _orth_init(dim)
                    self.steerers[n] = DiscreteSteerer(G)
                elif steerer_type == 'continuous':
                    A = _skew_init(dim, normalize_spectral=True)
                    self.steerers[n] = ContinuousSteerer(A)
                elif steerer_type == 'attn1':
                    self.steerers[n] = AttentionSteerer1(dim, torch.randn(dim, dim))
                elif steerer_type == 'attn2':
                    self.steerers[n] = AttentionSteerer2(dim, torch.randn(dim, dim))
                elif steerer_type == 'attn3':
                    self.steerers[n] = AttentionSteerer3(dim, torch.randn(dim, dim))
                else:
                    raise ValueError(f"Unknown steerer_type: {steerer_type}")

        # 记录 steerer 类型
        self._steerer_type = steerer_type

    # ---------- 小工具：统一安全归一化 ----------
    @staticmethod
    def _safe_norm(x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=1, eps=1e-8)

    # ---------- 工具：统一走 2D 分支 ----------
    def _d2(self, img: torch.Tensor) -> torch.Tensor:
        d2 = self.pool(self.backbone(img)).flatten(1)
        d2 = self.fc2d(d2)
        return self._safe_norm(d2)

    # ---------- 应用（唯一）steerer；未启用或 use_original_steerer=False => 恒等 ----------
    def _apply_single_steerer(self, desc, name, *, theta=None, power=1, use_original_steerer=True):
        if (not use_original_steerer) or (not self.use_steerer) or (self.steerers is None):
            return self._safe_norm(desc)

        s = self.steerers[name]
        out = desc
        # 注意：内部不做 normalize，出口统一一次
        if isinstance(s, DiscreteSteerer):
            # power=0 => 恒等
            if power and power > 0:
                out = s.steer_descriptions(out, power, normalize=False)
        elif isinstance(s, ContinuousSteerer):
            # theta=None/0 => 恒等
            if theta is not None and (isinstance(theta, float) or (isinstance(theta, torch.Tensor) and torch.any(theta != 0))):
                out = s.steer_descriptions(out, theta, normalize=False)
        else:  # AttentionSteerer1/2/3
            out = s(out)
        return self._safe_norm(out)

    # ---------------- forward ----------------
    def forward(
        self, img, pts: Optional[torch.Tensor] = None,
        *, theta=None, power=1,
        use_original_steerer=True,
        desc_type: Optional[str] = None
    ):
        apply = lambda x, name: self._apply_single_steerer(
            x, name, theta=theta, power=power, use_original_steerer=use_original_steerer
        )

        # ===== 推理：只返回指定分支，避免不必要计算 =====
        if desc_type is not None:
            if desc_type == '2d':
                d2 = self._d2(img)
                return apply(d2, '2d')

            elif desc_type in ('3d_1', 'fused_1', 'concat_1'):
                if pts is None:
                    raise ValueError("desc_type='3d_1'/'fused_1'/'concat_1' 需要提供 pts")
                d3_1 = self._safe_norm(self.pc_net(pts))
                if desc_type == '3d_1':
                    return apply(d3_1, '3d_1')
                d2 = self._d2(img)
                if desc_type == 'fused_1':
                    fused_1 = self._safe_norm(self.fuser1(torch.cat([d2, d3_1], dim=1)))
                    return apply(fused_1, 'fused_1')
                # ★ 先投影到 out_dim，再送入 steerer
                concat_1 = self._safe_norm(self.proj_concat1(torch.cat([d2, d3_1], dim=1)))
                return apply(concat_1, 'concat_1')

            elif desc_type in ('3d_2', 'fused_2', 'concat_2'):
                # ✅ 3d_2 始终为“图像-only”，不依赖 pts
                d3_2 = self._safe_norm(self.img3d_net(img))
                if desc_type == '3d_2':
                    return apply(d3_2, '3d_2')
                d2 = self._d2(img)
                if desc_type == 'fused_2':
                    fused_2 = self._safe_norm(self.fuser2(torch.cat([d2, d3_2], dim=1)))
                    return apply(fused_2, 'fused_2')
                # ★ 先投影到 out_dim，再送入 steerer
                concat_2 = self._safe_norm(self.proj_concat2(torch.cat([d2, d3_2], dim=1)))
                return apply(concat_2, 'concat_2')

            else:
                raise ValueError(f"Invalid desc_type '{desc_type}'")

        # ===== 训练：返回全部分支（需要 pts 以计算 3d_1；3d_2 不需要 pts） =====
        d2   = self._d2(img)
        if pts is None:
            raise ValueError("训练/返回全分支时需要 pts（因为 3d_1 依赖它）")
        d3_1 = self._safe_norm(self.pc_net(pts))
        d3_2 = self._safe_norm(self.img3d_net(img))   # ✅ 图像-only

        fused_1  = self._safe_norm(self.fuser1(torch.cat([d2, d3_1], dim=1)))
        fused_2  = self._safe_norm(self.fuser2(torch.cat([d2, d3_2], dim=1)))
        # ★ concat_*：先线性降维到 out_dim，再 L2Norm，然后才送入 steerer
        concat_1 = self._safe_norm(self.proj_concat1(torch.cat([d2, d3_1], dim=1)))
        concat_2 = self._safe_norm(self.proj_concat2(torch.cat([d2, d3_2], dim=1)))

        out = {
            '2d':       apply(d2,        '2d'),
            '3d_1':     apply(d3_1,      '3d_1'),
            '3d_2':     apply(d3_2,      '3d_2'),
            'fused_1':  apply(fused_1,   'fused_1'),
            'fused_2':  apply(fused_2,   'fused_2'),
            'concat_1': apply(concat_1,  'concat_1'),
            'concat_2': apply(concat_2,  'concat_2'),
        }
        return out
