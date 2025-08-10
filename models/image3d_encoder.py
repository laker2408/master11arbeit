import torch, torch.nn as nn, torch.nn.functional as F, timm


class Image3DEncoderViT(nn.Module):
    def __init__(self, out_dim=256, pretrained=True, checkpoint_path=None,
                 freeze_layers=10, use_pointcloud_guidance=True):
        super().__init__()

        # ViT-Base，输入 64×64 → 17 token（1 CLS + 16 patch）
        self.backbone = timm.create_model(
            'vit_base_patch16_224',
            pretrained=pretrained and checkpoint_path is None,
            img_size=64,
            num_classes=0
        )
        if checkpoint_path:
            state = torch.load(checkpoint_path, map_location='cpu')
            self.backbone.load_state_dict(state.get('model', state), strict=False)

        for n, p in self.backbone.named_parameters():
            if any(f'blocks.{i}' in n for i in range(freeze_layers)):
                p.requires_grad_(False)

        vit_dim = self.backbone.num_features      # 768
        self.use_guidance = use_pointcloud_guidance

        if use_pointcloud_guidance:
            self.pc_proj = nn.Sequential(
                nn.Linear(out_dim, 512), nn.ReLU(True), nn.Linear(512, vit_dim)
            )
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=vit_dim, num_heads=8, dropout=0.1, batch_first=True
            )
            self.fuse = nn.Sequential(
                nn.Linear(vit_dim * 2, 512), nn.ReLU(True),
                nn.Dropout(0.1), nn.Linear(512, out_dim)
            )
        else:
            self.fc = nn.Linear(vit_dim, out_dim)

    # ------------------------------------------------------------------
    def forward(self, img, pointcloud_features=None):
        """
        img  : [B,3,64,64]
        pc_f : [B,out_dim]  ← 3d_1 分支输出
        """
        # 获取真实的批次大小
        batch_size = img.size(0)
        
        img_feat = self.backbone.forward_features(img)

        # 强制转为连续内存，避免 view 报错
        img_feat = img_feat.contiguous()

        # 限制最大 token 数
        max_tokens = 512
        if img_feat.size(1) > max_tokens:
            img_feat = img_feat[:, :max_tokens, :]

        # 若是 [B,C,H,W] → 拉平为 [B,T,C]
        if img_feat.ndim == 4:                           # [B, C, H, W]
            B, C, H, W = img_feat.shape
            img_feat = (img_feat.view(B, C, H * W)
                                  .permute(0, 2, 1)     # [B,T,C]
                                  .contiguous())

        # 确保 img_feat 的形状正确
        if img_feat.size(0) != batch_size:
            print(f"Warning: img_feat batch size {img_feat.size(0)} != expected {batch_size}")
            # 如果批次大小不匹配，取前 batch_size 个
            img_feat = img_feat[:batch_size]

        cls_token = img_feat[:, 0]                       # [B,768]

        # -------- 点云引导 --------
        if self.use_guidance and pointcloud_features is not None:
            # 确保 pointcloud_features 的批次大小正确
            if pointcloud_features.size(0) != batch_size:
                print(f"Warning: pointcloud_features batch size {pointcloud_features.size(0)} != expected {batch_size}")
                # 如果批次大小不匹配，调整
                if pointcloud_features.size(0) > batch_size:
                    pointcloud_features = pointcloud_features[:batch_size]
                else:
                    # 如果 pointcloud_features 太小，重复填充
                    repeat_times = (batch_size + pointcloud_features.size(0) - 1) // pointcloud_features.size(0)
                    pointcloud_features = pointcloud_features.repeat(repeat_times, 1)[:batch_size]

            pc = self.pc_proj(pointcloud_features)       # [B,out_dim] → [B,768]

            # 确保所有张量的批次大小一致
            assert pc.size(0) == batch_size, f"pc batch size {pc.size(0)} != {batch_size}"
            assert img_feat.size(0) == batch_size, f"img_feat batch size {img_feat.size(0)} != {batch_size}"

            # 点云 query，图像 token key/value
            try:
                attn_pc, _ = self.cross_attn(
                    query=pc.unsqueeze(1),                  # [B,1,768]
                    key=img_feat, value=img_feat            # [B,T,768]
                )                                           # → [B,1,768]
            except RuntimeError as e:
                print(f"Cross attention error: {e}")
                print(f"Query shape: {pc.unsqueeze(1).shape}")
                print(f"Key/Value shape: {img_feat.shape}")
                print(f"Expected batch size: {batch_size}")
                # 回退到简单的融合方式
                attn_pc = pc.unsqueeze(1)

            fused = torch.cat([attn_pc.squeeze(1), pc], dim=1)  # [B,1536]
            desc  = self.fuse(fused)                    # [B,out_dim]
        else:
            desc = self.fc(cls_token)

        return F.normalize(desc, dim=1)