import torch, torch.nn as nn, torch.nn.functional as F, timm  # 导入PyTorch、神经网络模块、函数式API和timm库


class Image3DEncoderViT(nn.Module):
    def __init__(self, out_dim=256, pretrained=True, checkpoint_path=None,
                 freeze_layers=10, use_pointcloud_guidance=True):

        
        super().__init__()  # 调用父类初始化

        # ViT-Base，输入 64×64 → 17 token（1 CLS + 16 patch）
        self.backbone = timm.create_model(  # 创建ViT-Base模型
            'vit_base_patch16_224',  # 模型名称：基础ViT，16x16 patch，原始输入224x224
            pretrained=pretrained and checkpoint_path is None,  # 只有没有自定义检查点时才使用预训练
            img_size=64,  # 修改输入尺寸为64x64（会产生4x4=16个patch）
            num_classes=0  # 不需要分类头，只要特征提取
        )
        if checkpoint_path:  # 如果提供了自定义检查点
            state = torch.load(checkpoint_path, map_location='cpu')  # 加载检查点
            self.backbone.load_state_dict(state.get('model', state), strict=False)  # 加载模型权重，允许部分匹配

        # 冻结前freeze_layers层的参数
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

    # ------------------------------------------------------------------
    def forward(self, img, pointcloud_features=None):

        # 获取真实的批次大小
        batch_size = img.size(0)  # 从输入图像获取批次大小
        
        # 通过ViT backbone提取图像特征
        img_feat = self.backbone.forward_features(img)  # 提取特征，不经过分类头

        # 强制转为连续内存，避免 view 报错
        img_feat = img_feat.contiguous()  # 确保内存连续，便于后续reshape

        # 限制最大 token 数（防止内存溢出）
        max_tokens = 512  # 设置最大token数为512
        if img_feat.size(1) > max_tokens:  # 如果token数超过限制
            img_feat = img_feat[:, :max_tokens, :]  # 截断到max_tokens

        # 若是 [B,C,H,W] → 拉平为 [B,T,C]
        if img_feat.ndim == 4:                           # 如果是4维张量 [B, C, H, W]
            B, C, H, W = img_feat.shape  # 获取各维度大小
            img_feat = (img_feat.view(B, C, H * W)       # 重塑为 [B, C, H*W]
                                  .permute(0, 2, 1)       # 转置为 [B, H*W, C] 即 [B,T,C]
                                  .contiguous())          # 确保内存连续

        # 确保 img_feat 的形状正确
        if img_feat.size(0) != batch_size:  # 如果批次大小不匹配
            print(f"Warning: img_feat batch size {img_feat.size(0)} != expected {batch_size}")  # 打印警告
            # 如果批次大小不匹配，取前 batch_size 个
            img_feat = img_feat[:batch_size]  # 截断到正确的批次大小

        cls_token = img_feat[:, 0]                       # 提取CLS token [B,768]

        # -------- 点云引导 --------
        if self.use_guidance and pointcloud_features is not None:  # 如果使用点云引导且提供了点云特征
            # 确保 pointcloud_features 的批次大小正确
            if pointcloud_features.size(0) != batch_size:  # 如果点云特征批次大小不匹配
                print(f"Warning: pointcloud_features batch size {pointcloud_features.size(0)} != expected {batch_size}")  # 打印警告
                # 如果批次大小不匹配，调整
                if pointcloud_features.size(0) > batch_size:  # 如果点云特征太多
                    pointcloud_features = pointcloud_features[:batch_size]  # 截断
                else:  # 如果点云特征太少
                    # 如果 pointcloud_features 太小，重复填充
                    repeat_times = (batch_size + pointcloud_features.size(0) - 1) // pointcloud_features.size(0)  # 计算需要重复的次数
                    pointcloud_features = pointcloud_features.repeat(repeat_times, 1)[:batch_size]  # 重复并截断到batch_size

            pc = self.pc_proj(pointcloud_features)       # 投影点云特征 [B,out_dim] → [B,768]

            # 确保所有张量的批次大小一致
            assert pc.size(0) == batch_size, f"pc batch size {pc.size(0)} != {batch_size}"  # 断言pc批次大小正确
            assert img_feat.size(0) == batch_size, f"img_feat batch size {img_feat.size(0)} != {batch_size}"  # 断言img_feat批次大小正确

            # 点云 query，图像 token key/value
            try:  # 尝试执行交叉注意力
                attn_pc, _ = self.cross_attn(
                    query=pc.unsqueeze(1),                  # 点云作为query [B,1,768]
                    key=img_feat, value=img_feat            # 图像特征作为key和value [B,T,768]
                )                                           # 输出 → [B,1,768]
            except RuntimeError as e:  # 如果出现运行时错误
                print(f"Cross attention error: {e}")  # 打印错误信息
                print(f"Query shape: {pc.unsqueeze(1).shape}")  # 打印query形状
                print(f"Key/Value shape: {img_feat.shape}")  # 打印key/value形状
                print(f"Expected batch size: {batch_size}")  # 打印期望的批次大小
                # 回退到简单的融合方式
                attn_pc = pc.unsqueeze(1)  # 简单地增加一个维度作为fallback

            fused = torch.cat([attn_pc.squeeze(1), pc], dim=1)  # 拼接注意力结果和原始点云特征 [B,1536]
            desc  = self.fuse(fused)                    # 通过融合层得到最终特征 [B,out_dim]
        else:  # 如果不使用点云引导
            desc = self.fc(cls_token)  # 直接对CLS token做线性变换 [B,768] -> [B,out_dim]

        return F.normalize(desc, dim=1)  # L2归一化并返回 [B,out_dim]