import torch, torch.nn as nn, torch.nn.functional as F, timm  # 导入PyTorch、神经网络模块、函数式API和timm库


class Image3DEncoderViT(nn.Module):
    def __init__(self, out_dim=256, pretrained=True, checkpoint_path=None,
                 freeze_layers=10, use_pointcloud_guidance=True,
                 # ↓↓↓ 新增：自适应相关配置 ↓↓↓
                 input_size: int = 64,
                 resize_on_mismatch: bool = True,
                 keep_ratio: bool = False,
                 pad_value: float = 0.0):

        super().__init__()  # 调用父类初始化

        self.input_size = int(input_size)
        self.resize_on_mismatch = bool(resize_on_mismatch)
        self.keep_ratio = bool(keep_ratio)
        self.pad_value = float(pad_value)

        # ViT-Base，输入 64×64 → 17 token（1 CLS + 16 patch）
        self.backbone = timm.create_model(  # 创建ViT-Base模型
            'vit_base_patch16_224',  # 模型名称：基础ViT，16x16 patch，原始输入224x224
            pretrained=pretrained and checkpoint_path is None,  # 只有没有自定义检查点时才使用预训练
            img_size=self.input_size,  # 用可配置 input_size
            num_classes=0  # 不需要分类头，只要特征提取
        )
        if checkpoint_path:  # 如果提供了自定义检查点
            state = torch.load(checkpoint_path, map_location='cpu')  # 加载检查点
            self.backbone.load_state_dict(state.get('model', state), strict=False)  # 允许部分匹配

        # 冻结前 freeze_layers 个 block 的参数
        for n, p in self.backbone.named_parameters():  # 遍历所有命名参数
            if any(f'blocks.{i}' in n for i in range(freeze_layers)):  # 如果参数名包含前N个块
                p.requires_grad_(False)  # 冻结该参数，不参与梯度更新

        vit_dim = self.backbone.num_features      # 获取ViT特征维度，通常是768
        self.use_guidance = use_pointcloud_guidance  # 保存是否使用点云引导的标志

        if use_pointcloud_guidance:  # 如果使用点云引导
            # 点云特征投影层：将点云特征投影到ViT维度
            self.pc_proj = nn.Sequential(
                nn.Linear(out_dim, 512), nn.ReLU(True), nn.Linear(512, vit_dim)  # out_dim->512->768
            )
            # 交叉注意力层：点云特征作为query，图像特征作为key/value
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=vit_dim,  # 嵌入维度768
                num_heads=8,  # 8个注意力头
                dropout=0.1,  # dropout率0.1
                batch_first=True  # 批次维度在前
            )
            # 融合层：将交叉注意力结果和原始点云特征融合
            self.fuse = nn.Sequential(
                nn.Linear(vit_dim * 2, 512), nn.ReLU(True),  # 1536->512
                nn.Dropout(0.1), nn.Linear(512, out_dim)  # 512->out_dim
            )
        else:  # 如果不使用点云引导
            self.fc = nn.Linear(vit_dim, out_dim)  # 简单的线性投影：768->out_dim

    # —— 新增：把任意尺寸适配为模型期望尺寸 ——
    def _resize_like_model(self, img: torch.Tensor) -> torch.Tensor:
        H, W = img.shape[-2:]
        if not self.resize_on_mismatch:
            return img
        if H == self.input_size and W == self.input_size:
            return img

        if self.keep_ratio:
            # 保比例缩放 + 居中 pad
            scale = min(self.input_size / H, self.input_size / W)
            new_h = max(1, int(round(H * scale)))
            new_w = max(1, int(round(W * scale)))
            img = F.interpolate(img, size=(new_h, new_w), mode='bilinear', align_corners=False)
            pad_h = self.input_size - new_h
            pad_w = self.input_size - new_w
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            img = F.pad(img, (pad_left, pad_right, pad_top, pad_bottom),
                        mode='constant', value=self.pad_value)
            return img
        else:
            # 直接缩放到 (input_size, input_size)
            return F.interpolate(img, size=(self.input_size, self.input_size),
                                 mode='bilinear', align_corners=False)

    # ------------------------------------------------------------------
    def forward(self, img, pointcloud_features=None):
        # 关键：先自适应到模型尺寸，避免 timm 的 img_size 断言
        img = self._resize_like_model(img)

        # 获取真实的批次大小
        batch_size = img.size(0)  # 从输入图像获取批次大小
        
        # 通过ViT backbone提取图像特征
        img_feat = self.backbone.forward_features(img)  # 提取特征，不经过分类头

        # 强制转为连续内存，避免 view 报错
        img_feat = img_feat.contiguous()  # 确保内存连续，便于后续reshape

        # 限制最大 token 数（防止内存溢出）
        max_tokens = 512  # 设置最大token数为512
        if img_feat.ndim == 3 and img_feat.size(1) > max_tokens:  # 如果token数超过限制
            img_feat = img_feat[:, :max_tokens, :]  # 截断到max_tokens

        # 若是 [B,C,H,W] → 拉平为 [B,T,C]（通常 ViT 返回 [B,T,C]，但兜底处理不害羞）
        if img_feat.ndim == 4:                           # 如果是4维张量 [B, C, H, W]
            B, C, H, W = img_feat.shape  # 获取各维度大小
            img_feat = (img_feat.view(B, C, H * W)       # 重塑为 [B, C, H*W]
                                  .permute(0, 2, 1)       # 转置为 [B, H*W, C] 即 [B,T,C]
                                  .contiguous())          # 确保内存连续

        # 确保 img_feat 的形状正确
        if img_feat.size(0) != batch_size:  # 如果批次大小不匹配
            # 尽量对齐到 batch_size
            img_feat = img_feat[:batch_size]

        cls_token = img_feat[:, 0]  # 提取CLS token [B,768]

        # -------- 点云引导 --------
        if self.use_guidance and pointcloud_features is not None:  # 如果使用点云引导且提供了点云特征
            # 对齐 batch
            if pointcloud_features.size(0) != batch_size:
                if pointcloud_features.size(0) > batch_size:
                    pointcloud_features = pointcloud_features[:batch_size]
                else:
                    repeat_times = (batch_size + pointcloud_features.size(0) - 1) // pointcloud_features.size(0)
                    pointcloud_features = pointcloud_features.repeat(repeat_times, 1)[:batch_size]

            pc = self.pc_proj(pointcloud_features)  # [B,out_dim] → [B,768]

            # 点云 query，图像 token key/value
            try:
                attn_pc, _ = self.cross_attn(
                    query=pc.unsqueeze(1),         # [B,1,768]
                    key=img_feat, value=img_feat   # [B,T,768]
                )                                   # → [B,1,768]
            except RuntimeError:
                attn_pc = pc.unsqueeze(1)          # fallback：直接用 pc

            fused = torch.cat([attn_pc.squeeze(1), pc], dim=1)  # [B,1536]
            desc  = self.fuse(fused)                            # [B,out_dim]
        else:
            desc = self.fc(cls_token)  # 简单的线性投影 [B,768] -> [B,out_dim]

        return F.normalize(desc, dim=1)  # L2归一化并返回 [B,out_dim]
