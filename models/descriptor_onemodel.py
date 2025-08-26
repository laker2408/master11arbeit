# models/descriptor_onemodel.py
from typing import Optional  # 导入可选类型注解
import torch  # 导入PyTorch主库
import torch.nn as nn  # 导入神经网络模块
import torch.nn.functional as F  # 导入函数式API
from torchvision.models import resnet18, ResNet18_Weights  # 导入ResNet18模型和预训练权重

# ---------- 自家模块 ----------
from .pointnet_encoder import PointNetPPEncoder  # 导入点云编码器(PointNet++)
from .image3d_encoder  import Image3DEncoderViT  # 导入3D图像编码器(基于ViT)
from .steerer          import (  # 导入各种转向器模块
    DiscreteSteerer, ContinuousSteerer,  # 离散和连续转向器
    AttentionSteerer1, AttentionSteerer2, AttentionSteerer3  # 三种注意力转向器
)

__all__ = ['MultiDescriptor']  # 模块导出列表


# ---------- 初始化工具 ----------
def _orth_init(dim: int) -> torch.Tensor:
    # 正交初始化（det > 0）
    q, _ = torch.linalg.qr(torch.randn(dim, dim))  # QR分解随机矩阵得到正交矩阵
    if torch.linalg.det(q) < 0:  # 如果行列式小于0
        q[:, 0] *= -1  # 翻转第一列使行列式为正
    return q  # 返回正交矩阵

def _skew_init(dim: int, normalize_spectral: bool = True) -> torch.Tensor:
    # 斜对称初始化（||A||_2 ≈ 1，theta 的尺度更可控）
    b = torch.randn(dim, dim)  # 生成随机矩阵
    a = 0.5 * (b - b.T)  # 构造斜对称矩阵 A = (B - B^T) / 2
    if normalize_spectral:  # 如果需要谱归一化
        try:
            s = torch.linalg.matrix_norm(a, 2)  # 计算2范数(谱范数)
        except Exception:  # 如果计算失败
            s = torch.linalg.svdvals(a)[0]  # 使用SVD获取最大奇异值
        a = a / (float(s) + 1e-6)  # 归一化使谱范数约为1
    return a  # 返回斜对称矩阵


class MultiDescriptor(nn.Module):
    def __init__(
        self,
        out_dim: int = 256,  # 输出特征维度
        pretrained: bool = True,  # 是否使用预训练权重
        *,
        # --- steerer（五选一，且只会应用这一种） ---
        use_steerer: bool = False,  # 是否使用转向器
        steerer_type: str = 'discrete',   # 转向器类型：discrete | continuous | attn1 | attn2 | attn3
        # --- 兼容旧参：保留开关（当前实现未用到该功能） ---
        enable_3d_complementarity: bool = False,  # 3D互补性开关（保留但未使用）
        # patch 友好：更细特征图
        patch_friendly_backbone: bool = True,  # 是否使用patch友好的backbone（更高分辨率特征图）
    ):
        """
        说明：
          - 2d   ：ResNet18 图像分支
          - 3d_1 ：点云编码（PointNet++），需要 pts
          - 3d_2 ：图像编码（Image3DEncoderViT），不使用点云引导
          - fused_*/concat_* ：在 out_dim 维上做融合与投影
        """
        super().__init__()  # 调用父类初始化

        # ─────────────── 2D CNN backbone ───────────────
        res = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)  # 加载ResNet18模型
        if patch_friendly_backbone:  # 如果使用patch友好模式
            # 经典 patch trick：conv1 3x3/stride=1，无 maxpool
            res.conv1   = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)  # 修改第一层卷积：步长改为1
            res.maxpool = nn.Identity()  # 移除最大池化层，保持更高分辨率
        self.backbone = nn.Sequential(*list(res.children())[:-2])  # 去掉最后的全局池化和分类层 -> (B,512,H',W')
        self.pool     = nn.AdaptiveAvgPool2d(1)  # 自适应平均池化到1x1
        self.fc2d     = nn.Sequential(  # 2D特征的全连接层
            nn.Linear(512, 512), nn.ReLU(True), nn.Linear(512, out_dim)  # 512->512->out_dim
        )

        # ─────────────── 3D 分支 ───────────────
        self.pc_net    = PointNetPPEncoder(out_dim)          # 3d_1：点云编码器，需要 pts
        self.img3d_net = Image3DEncoderViT(                  # 3d_2：基于图像的3D编码器
            out_dim,  # 输出维度
            pretrained=pretrained,  # 是否预训练
            checkpoint_path=None,  # 检查点路径
            freeze_layers=8,  # 冻结前8层
            use_pointcloud_guidance=False  # 不使用点云引导
        )

        self.enable_3d_complementarity = enable_3d_complementarity  # 保存3D互补性标志

        # ─────────────── fuser / concat 层 ───────────────
        self.fuser1 = nn.Sequential(nn.Linear(out_dim*2, 512),  # 融合器1：用于2d+3d_1
                                    nn.ReLU(True), nn.Linear(512, out_dim))  # 2*out_dim->512->out_dim
        self.fuser2 = nn.Sequential(nn.Linear(out_dim*2, 512),  # 融合器2：用于2d+3d_2
                                    nn.ReLU(True), nn.Linear(512, out_dim))  # 2*out_dim->512->out_dim
        # concat 先降回 out_dim 再 L2Norm，更好训
        self.proj_concat1 = nn.Linear(out_dim*2, out_dim, bias=False)  # 拼接投影1：2*out_dim->out_dim
        self.proj_concat2 = nn.Linear(out_dim*2, out_dim, bias=False)  # 拼接投影2：2*out_dim->out_dim

        names = ['2d', '3d_1', '3d_2', 'fused_1', 'fused_2', 'concat_1', 'concat_2']  # 所有分支名称

        # ─────────────── 单一 Steerer 系统（五选一） ───────────────
        self.use_steerer = use_steerer  # 保存是否使用转向器
        self.steerers    = None  # 初始化转向器字典为None
        if use_steerer:  # 如果启用转向器
            self.steerers = nn.ModuleDict()  # 创建模块字典
            for n in names:  # 为每个分支创建转向器
                # 所有分支（含 concat_*）进入 steerer 前的维度都是 out_dim
                dim = out_dim  # 设置维度
                if steerer_type == 'discrete':  # 离散转向器
                    G = _orth_init(dim)  # 初始化正交矩阵
                    self.steerers[n] = DiscreteSteerer(G)  # 创建离散转向器
                elif steerer_type == 'continuous':  # 连续转向器
                    A = _skew_init(dim, normalize_spectral=True)  # 初始化斜对称矩阵
                    self.steerers[n] = ContinuousSteerer(A)  # 创建连续转向器
                elif steerer_type == 'attn1':  # 注意力转向器1
                    self.steerers[n] = AttentionSteerer1(dim, torch.randn(dim, dim))  # 创建注意力转向器1
                elif steerer_type == 'attn2':  # 注意力转向器2
                    self.steerers[n] = AttentionSteerer2(dim, torch.randn(dim, dim))  # 创建注意力转向器2
                elif steerer_type == 'attn3':  # 注意力转向器3
                    self.steerers[n] = AttentionSteerer3(dim, torch.randn(dim, dim))  # 创建注意力转向器3
                else:
                    raise ValueError(f"Unknown steerer_type: {steerer_type}")  # 未知类型报错

        # 记录类型
        self._steerer_type = steerer_type  # 保存转向器类型

    # ---------- 工具 ----------
    @staticmethod
    def _safe_norm(x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=1, eps=1e-8)  # 安全的L2归一化，避免除零

    # ---------- 2D 路径 ----------
    def _d2(self, img: torch.Tensor) -> torch.Tensor:
        d2 = self.pool(self.backbone(img)).flatten(1)  # 通过backbone+池化，然后展平
        d2 = self.fc2d(d2)  # 通过全连接层
        return self._safe_norm(d2)  # 归一化后返回

    # ---------- steerer 应用 ----------
    def _apply_single_steerer(self, desc, name, *, theta=None, power=1, use_original_steerer=True):
        # 关闭开关/未配置 steerer：直接规范化返回
        if (not use_original_steerer) or (not self.use_steerer) or (self.steerers is None):  # 如果不使用转向器
            return self._safe_norm(desc)  # 直接归一化返回

        s = self.steerers[name]  # 获取对应分支的转向器
        out = desc  # steerer 内部不归一化，出口统一一次

        # ── 离散：只看 power ──
        if isinstance(s, DiscreteSteerer):  # 如果是离散转向器
            if isinstance(power, torch.Tensor):  # 如果power是张量
                use = bool(torch.any(power != 0))  # 检查是否有非零值
            else:
                use = bool(power)  # 直接转换为布尔值
            if use:  # 如果需要使用
                out = s.steer_descriptions(out, power, normalize=False)  # 应用离散转向

        # ── 连续：只看 theta ──
        elif isinstance(s, ContinuousSteerer):  # 如果是连续转向器
            if isinstance(theta, float):  # 如果theta是浮点数
                use = abs(theta) > 1e-8  # 检查是否大于阈值
            elif isinstance(theta, torch.Tensor):  # 如果theta是张量
                use = torch.any(~torch.isclose(theta, torch.zeros_like(theta), atol=1e-8, rtol=0.0))  # 检查是否有非零值
            else:
                use = False  # 其他情况不使用
            if use:  # 如果需要使用
                out = s.steer_descriptions(out, theta, normalize=False)  # 应用连续转向

        # ── 注意力：总是应用（不看 theta/power） ──
        else:  # AttentionSteerer1/2/3
            out = s(out)  # 直接应用注意力转向器

        return self._safe_norm(out)  # 归一化后返回

    # ---------------- forward ----------------
    def forward(
        self, img: torch.Tensor, pts: Optional[torch.Tensor] = None,  # 输入图像和可选的点云
        *, theta=None, power=1,  # 转向参数
        use_original_steerer=True,  # 是否使用原始转向器
        desc_type: Optional[str] = None  # 指定返回的描述符类型
    ):
        apply = lambda x, name: self._apply_single_steerer(  # 定义应用转向器的lambda函数
            x, name, theta=theta, power=power, use_original_steerer=use_original_steerer
        )

        # ===== 推理：只返回指定分支，避免不必要计算 =====
        if desc_type is not None:  # 如果指定了描述符类型
            if desc_type == '2d':  # 如果是2D描述符
                d2 = self._d2(img)  # 计算2D特征
                return apply(d2, '2d')  # 应用转向器并返回

            elif desc_type in ('3d_1', 'fused_1', 'concat_1'):  # 如果是需要点云的分支
                if pts is None:  # 检查点云是否提供
                    raise ValueError("desc_type='3d_1'/'fused_1'/'concat_1' 需要提供 pts")
                d3_1 = self._safe_norm(self.pc_net(pts))  # 计算点云特征
                if desc_type == '3d_1':  # 如果只要3d_1
                    return apply(d3_1, '3d_1')  # 应用转向器并返回
                d2 = self._d2(img)  # 计算2D特征
                if desc_type == 'fused_1':  # 如果是融合特征1
                    fused_1 = self._safe_norm(self.fuser1(torch.cat([d2, d3_1], dim=1)))  # 融合并归一化
                    return apply(fused_1, 'fused_1')  # 应用转向器并返回
                # 先投影到 out_dim，再送入 steerer
                concat_1 = self._safe_norm(self.proj_concat1(torch.cat([d2, d3_1], dim=1)))  # 拼接、投影、归一化
                return apply(concat_1, 'concat_1')  # 应用转向器并返回

            elif desc_type in ('3d_2', 'fused_2', 'concat_2'):  # 如果是基于图像的3D分支
                d3_2 = self._safe_norm(self.img3d_net(img))   # 图像-only：计算图像3D特征
                if desc_type == '3d_2':  # 如果只要3d_2
                    return apply(d3_2, '3d_2')  # 应用转向器并返回
                d2 = self._d2(img)  # 计算2D特征
                if desc_type == 'fused_2':  # 如果是融合特征2
                    fused_2 = self._safe_norm(self.fuser2(torch.cat([d2, d3_2], dim=1)))  # 融合并归一化
                    return apply(fused_2, 'fused_2')  # 应用转向器并返回
                # 先投影到 out_dim，再送入 steerer
                concat_2 = self._safe_norm(self.proj_concat2(torch.cat([d2, d3_2], dim=1)))  # 拼接、投影、归一化
                return apply(concat_2, 'concat_2')  # 应用转向器并返回

            else:
                raise ValueError(f"Invalid desc_type '{desc_type}'")  # 无效的描述符类型

        # ===== 训练：返回全部分支（需要 pts 以计算 3d_1；3d_2 不需要 pts） =====
        d2   = self._d2(img)  # 计算2D特征
        if pts is None:  # 检查点云是否提供
            raise ValueError("训练/返回全分支时需要 pts（因为 3d_1 依赖它）")
        d3_1 = self._safe_norm(self.pc_net(pts))  # 计算点云特征
        d3_2 = self._safe_norm(self.img3d_net(img))   # 图像-only：计算图像3D特征

        fused_1  = self._safe_norm(self.fuser1(torch.cat([d2, d3_1], dim=1)))  # 融合2d和3d_1
        fused_2  = self._safe_norm(self.fuser2(torch.cat([d2, d3_2], dim=1)))  # 融合2d和3d_2
        # concat_*：先线性降维到 out_dim，再 L2Norm，然后才送入 steerer
        concat_1 = self._safe_norm(self.proj_concat1(torch.cat([d2, d3_1], dim=1)))  # 拼接2d和3d_1并投影
        concat_2 = self._safe_norm(self.proj_concat2(torch.cat([d2, d3_2], dim=1)))  # 拼接2d和3d_2并投影

        out = {  # 构建输出字典
            '2d':       apply(d2,        '2d'),       # 2D特征
            '3d_1':     apply(d3_1,      '3d_1'),     # 点云特征
            '3d_2':     apply(d3_2,      '3d_2'),     # 图像3D特征
            'fused_1':  apply(fused_1,   'fused_1'),  # 融合特征1
            'fused_2':  apply(fused_2,   'fused_2'),  # 融合特征2
            'concat_1': apply(concat_1,  'concat_1'), # 拼接特征1
            'concat_2': apply(concat_2,  'concat_2'), # 拼接特征2
        }
        return out  # 返回所有分支的结果