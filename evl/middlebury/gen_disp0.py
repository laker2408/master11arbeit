#!/usr/bin/env python3
"""
true_dense_stereo_allpixel.py
- 真正的每像素dense stereo：每个像素提取一个descriptor
- 使用滑动窗口在原始分辨率上进行匹配
- 支持Middlebury benchmark格式
"""

import os, sys, cv2, torch, pathlib, argparse
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from scipy.ndimage import median_filter
import torch.nn.functional as F
import warnings
warnings.filterwarnings('ignore')

sys.path.append('/home/chen/projects/master')
from models.descriptor_model import MultiDescriptor

# ---------- Parameters ---------- #
DESC_DIM = 256
MODEL_PTH = '/home/chen/projects/model_2d_steerer_continuous.pth'
SOFT_TEMP = 0.1
USE_FP16 = True
PATCH_SIZE = 64  # 提取descriptor的patch大小
STRIDE = 32      # 提取descriptor的步长
MAX_DISP = 128   # 最大视差搜索范围
BATCH_SIZE = 16  # 批处理大小
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---------- PFM I/O ---------- #
def save_pfm(path, img):
    """Save disparity map in PFM format"""
    img = np.flipud(img.astype(np.float32))
    with open(path, 'wb') as f:
        f.write(b'Pf\n')
        f.write(f"{img.shape[1]} {img.shape[0]}\n".encode())
        f.write(b'-1.0\n')
        img.tofile(f)

def load_pfm(path):
    """Load PFM file"""
    with open(path, 'rb') as f:
        header = f.readline().decode().strip()
        color = header == 'PF'
        
        dim_match = f.readline().decode().strip()
        width, height = map(int, dim_match.split())
        
        scale = float(f.readline().decode().strip())
        endian = '<' if scale < 0 else '>'
        scale = abs(scale)
        
        data = np.fromfile(f, endian + 'f')
        shape = (height, width, 3) if color else (height, width)
        data = data.reshape(shape)
        return np.flipud(data)

# ---------- Per-Pixel Descriptor Extractor ---------- #
class PerPixelDescriptor(torch.nn.Module):
    def __init__(self, ckpt):
        super().__init__()
        base = MultiDescriptor()
        
        # 加载预训练权重，跳过steerer参数
        filtered = {
            k.replace('module.', ''): v
            for k, v in ckpt['state_dict'].items()
            if not k.replace('module.', '').startswith('steerers.')
        }
        base.load_state_dict(filtered, strict=False)
        
        self.features = torch.nn.Sequential(*list(base.backbone.children())[:-2])
        
        # 获取特征维度
        with torch.no_grad():
            dummy = torch.zeros(1, 3, PATCH_SIZE, PATCH_SIZE)
            feat = self.features(dummy)
            C_feat = feat.shape[1]
        
        self.proj = torch.nn.Conv2d(C_feat, DESC_DIM, 1, bias=False)
        self.pool = torch.nn.AdaptiveAvgPool2d(1)
        
    def forward(self, patches):
        """
        patches: [B, 3, H, W] - 批量图像patch
        返回: [B, DESC_DIM] - 每个patch的descriptor
        """
        feat = self.features(patches)  # [B, C, H', W']
        feat = self.proj(feat)         # [B, DESC_DIM, H', W']
        feat = self.pool(feat)         # [B, DESC_DIM, 1, 1]
        feat = feat.flatten(1)         # [B, DESC_DIM]
        return F.normalize(feat, dim=1)

# ---------- 每像素Descriptor提取 ---------- #
def extract_per_pixel_descriptors(image, model, patch_size=PATCH_SIZE):
    """
    为图像的每个像素提取descriptor
    image: [H, W, 3] numpy array, 范围[0,1]
    返回: [H, W, DESC_DIM] numpy array
    """
    H, W = image.shape[:2]
    half_patch = patch_size // 2
    
    # 对图像进行padding
    padded = np.pad(image, ((half_patch, half_patch), (half_patch, half_patch), (0, 0)), 
                   mode='reflect')
    
    # 初始化输出
    descriptors = np.zeros((H, W, DESC_DIM), dtype=np.float32)
    
    # 预处理：转换为tensor格式
    padded_tensor = torch.from_numpy(padded).permute(2, 0, 1).unsqueeze(0).to(device)
    padded_tensor = (padded_tensor - 0.5) / 0.5
    
    # 批量提取descriptors
    with torch.no_grad():
        # 使用滑动窗口提取所有patch
        patches = []
        coords = []
        
        for y in range(H):
            for x in range(W):
                # 提取patch
                y_start = y
                y_end = y + patch_size
                x_start = x  
                x_end = x + patch_size
                
                patch = padded_tensor[:, :, y_start:y_end, x_start:x_end]
                patches.append(patch)
                coords.append((y, x))
                
                # 批量处理
                if len(patches) == BATCH_SIZE:
                    batch_patches = torch.cat(patches, dim=0)
                    
                    if USE_FP16:
                        with torch.cuda.amp.autocast():
                            batch_desc = model(batch_patches)
                    else:
                        batch_desc = model(batch_patches)
                    
                    # 保存结果
                    for i, (py, px) in enumerate(coords):
                        descriptors[py, px] = batch_desc[i].cpu().numpy()
                    
                    patches = []
                    coords = []
        
        # 处理剩余的patches
        if patches:
            batch_patches = torch.cat(patches, dim=0)
            
            if USE_FP16:
                with torch.cuda.amp.autocast():
                    batch_desc = model(batch_patches)
            else:
                batch_desc = model(batch_patches)
            
            for i, (py, px) in enumerate(coords):
                descriptors[py, px] = batch_desc[i].cpu().numpy()
    
    return descriptors

# ---------- 每像素Stereo匹配 ---------- #
def per_pixel_stereo_matching(desc_L, desc_R, max_disp=MAX_DISP):
    """
    每像素stereo匹配
    desc_L, desc_R: [H, W, DESC_DIM]
    返回: [H, W] 视差图
    """
    H, W = desc_L.shape[:2]
    disp_map = np.zeros((H, W), dtype=np.float32)
    
    print("   • 进行每像素stereo匹配...")
    
    for y in tqdm(range(H), desc="Per-pixel matching"):
        for x in range(W):
            left_desc = desc_L[y, x]  # [DESC_DIM]
            
            # 在右图像的对应行上搜索匹配
            x_min = max(0, x - max_disp)
            x_max = x + 1
            
            if x_min >= x_max:
                continue
                
            # 提取右图像候选点的descriptors
            right_candidates = desc_R[y, x_min:x_max]  # [num_candidates, DESC_DIM]
            
            if right_candidates.size == 0:
                continue
            
            # 计算相似度
            similarities = np.dot(right_candidates, left_desc)  # [num_candidates]
            
            # Soft-argmax匹配
            similarities = similarities / SOFT_TEMP
            weights = np.exp(similarities)
            weights = weights / np.sum(weights)
            
            # 计算期望视差
            disparities = np.arange(len(similarities))
            expected_disp = np.sum(weights * disparities)
            
            disp_map[y, x] = expected_disp
    
    return disp_map

# ---------- 真正的Dense Stereo ---------- #
@torch.no_grad()
def run_true_dense_stereo(scene: pathlib.Path, tag='true_dense'):
    """运行真正的每像素dense stereo"""
    print(f"▶ Running TRUE per-pixel dense stereo on {scene.name}")
    
    # 加载图像
    L = cv2.cvtColor(cv2.imread(str(scene/'im0.png')), cv2.COLOR_BGR2RGB).astype(np.float32)/255.
    R = cv2.cvtColor(cv2.imread(str(scene/'im1.png')), cv2.COLOR_BGR2RGB).astype(np.float32)/255.
    H, W = L.shape[:2]
    print(f"   • 图像尺寸: {W}×{H}")
    
    # 为了演示，我们先在小分辨率上运行
    if H > 400 or W > 400:
        print(f"   • 图像过大，缩放到合适大小进行演示...")
        scale = min(400/H, 400/W)
        new_H, new_W = int(H * scale), int(W * scale)
        L = cv2.resize(L, (new_W, new_H))
        R = cv2.resize(R, (new_W, new_H))
        H, W = new_H, new_W
        print(f"   • 缩放后尺寸: {W}×{H}")
    
    # 加载模型
    ckpt = torch.load(MODEL_PTH, map_location='cpu')
    model = PerPixelDescriptor(ckpt).to(device).eval()
    
    print(f"   • 为每个像素提取descriptor...")
    print(f"   • Patch size: {PATCH_SIZE}×{PATCH_SIZE}")
    print(f"   • Descriptor dim: {DESC_DIM}")
    
    # 提取每像素descriptors
    desc_L = extract_per_pixel_descriptors(L, model)
    desc_R = extract_per_pixel_descriptors(R, model)
    
    print(f"   • 左图descriptors: {desc_L.shape}")
    print(f"   • 右图descriptors: {desc_R.shape}")
    
    # 每像素stereo匹配
    disp_map = per_pixel_stereo_matching(desc_L, desc_R, max_disp=min(MAX_DISP, W//4))
    
    # 后处理
    disp_map = median_filter(disp_map, size=3)
    disp_map = np.maximum(disp_map, 0)
    
    # 如果原始图像被缩放了，需要放大视差图
    if 'scale' in locals():
        original_H, original_W = cv2.imread(str(scene/'im0.png')).shape[:2]
        disp_map = cv2.resize(disp_map, (original_W, original_H)) / scale
    
    # 保存结果
    pfm_path = scene / f'disp0_{tag}.pfm'
    save_pfm(pfm_path, disp_map)
    
    # 创建符号链接
    symlink = scene / 'disp0.pfm'
    if symlink.exists() or symlink.is_symlink():
        symlink.unlink()
    symlink.symlink_to(pfm_path.name)
    
    print(f"   ✅ 保存完成: {pfm_path.name} -> disp0.pfm")
    
    # 可视化
    disp_vis = np.clip(disp_map, 0, np.percentile(disp_map, 95))
    plt.imsave(scene / f'disp_vis_{tag}.png', disp_vis, cmap='jet')
    
    return disp_map

# ---------- 优化版本：稀疏采样 ---------- #
@torch.no_grad()
def run_sparse_dense_stereo(scene: pathlib.Path, tag='sparse_dense', stride=8):
    """
    优化版本：稀疏采样然后插值
    更实用的per-pixel dense stereo
    """
    print(f"▶ Running sparse-dense stereo on {scene.name} (stride={stride})")
    
    # 加载图像
    L = cv2.cvtColor(cv2.imread(str(scene/'im0.png')), cv2.COLOR_BGR2RGB).astype(np.float32)/255.
    R = cv2.cvtColor(cv2.imread(str(scene/'im1.png')), cv2.COLOR_BGR2RGB).astype(np.float32)/255.
    H, W = L.shape[:2]
    print(f"   • 图像尺寸: {W}×{H}")
    
    # 加载模型
    ckpt = torch.load(MODEL_PTH, map_location='cpu')
    model = PerPixelDescriptor(ckpt).to(device).eval()
    
    # 稀疏采样位置
    y_coords = np.arange(0, H, stride)
    x_coords = np.arange(0, W, stride)
    
    print(f"   • 稀疏采样: {len(y_coords)}×{len(x_coords)} = {len(y_coords)*len(x_coords)} 个点")
    
    # 提取稀疏descriptor
    sparse_points = []
    sparse_disps = []
    
    half_patch = PATCH_SIZE // 2
    padded_L = np.pad(L, ((half_patch, half_patch), (half_patch, half_patch), (0, 0)), mode='reflect')
    padded_R = np.pad(R, ((half_patch, half_patch), (half_patch, half_patch), (0, 0)), mode='reflect')
    
    for y in tqdm(y_coords, desc="Sparse sampling"):
        for x in x_coords:
            # 提取左图patch
            patch_L = padded_L[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
            patch_L_tensor = torch.from_numpy(patch_L).permute(2,0,1).unsqueeze(0).to(device)
            patch_L_tensor = (patch_L_tensor - 0.5) / 0.5
            
            if USE_FP16:
                with torch.cuda.amp.autocast():
                    desc_L = model(patch_L_tensor).squeeze(0).cpu().numpy()
            else:
                desc_L = model(patch_L_tensor).squeeze(0).cpu().numpy()
            
            # 在右图搜索匹配
            best_disp = 0
            best_sim = -1
            
            search_range = min(MAX_DISP, x)
            for d in range(search_range):
                x_r = x - d
                if x_r < 0:
                    break
                    
                patch_R = padded_R[y:y+PATCH_SIZE, x_r:x_r+PATCH_SIZE]
                patch_R_tensor = torch.from_numpy(patch_R).permute(2,0,1).unsqueeze(0).to(device)
                patch_R_tensor = (patch_R_tensor - 0.5) / 0.5
                
                if USE_FP16:
                    with torch.cuda.amp.autocast():
                        desc_R = model(patch_R_tensor).squeeze(0).cpu().numpy()
                else:
                    desc_R = model(patch_R_tensor).squeeze(0).cpu().numpy()
                
                sim = np.dot(desc_L, desc_R)
                if sim > best_sim:
                    best_sim = sim
                    best_disp = d
            
            sparse_points.append([x, y])
            sparse_disps.append(best_disp)
    
    # 插值到全分辨率
    sparse_points = np.array(sparse_points)
    sparse_disps = np.array(sparse_disps)
    
    y_grid, x_grid = np.mgrid[0:H, 0:W]
    disp_map = griddata(sparse_points, sparse_disps, (x_grid, y_grid), 
                       method='linear', fill_value=0)
    
    # 填充空洞
    mask_holes = disp_map == 0
    if np.any(mask_holes):
        disp_nn = griddata(sparse_points, sparse_disps, (x_grid, y_grid), method='nearest')
        disp_map[mask_holes] = disp_nn[mask_holes]
    
    # 后处理
    disp_map = median_filter(disp_map, size=5)
    disp_map = np.maximum(disp_map, 0)
    
    # 保存结果
    pfm_path = scene / f'disp0_{tag}.pfm'
    save_pfm(pfm_path, disp_map)
    
    symlink = scene / 'disp0.pfm'
    if symlink.exists() or symlink.is_symlink():
        symlink.unlink()
    symlink.symlink_to(pfm_path.name)
    
    print(f"   ✅ 保存完成: {pfm_path.name} -> disp0.pfm")
    
    # 可视化
    disp_vis = np.clip(disp_map, 0, np.percentile(disp_map, 95))
    plt.imsave(scene / f'disp_vis_{tag}.png', disp_vis, cmap='jet')
    
    return disp_map

# ---------- SIFT Baseline ---------- #
def run_sift_stereo(scene: pathlib.Path, tag='sift'):
    """改进的SIFT stereo baseline"""
    print(f"▶ Running SIFT stereo on {scene.name}")
    
    imgL = cv2.imread(str(scene / 'im0.png'), cv2.IMREAD_GRAYSCALE)
    imgR = cv2.imread(str(scene / 'im1.png'), cv2.IMREAD_GRAYSCALE)
    H, W = imgL.shape
    
    # 提取SIFT特征
    sift = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.04, edgeThreshold=10)
    kp1, des1 = sift.detectAndCompute(imgL, None)
    kp2, des2 = sift.detectAndCompute(imgR, None)
    
    if des1 is None or des2 is None:
        print("⚠️  未检测到SIFT特征")
        return np.zeros((H, W), dtype=np.float32)
    
    print(f"   • SIFT特征点数: L={len(kp1)}, R={len(kp2)}")
    
    # 特征匹配
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    matches = bf.knnMatch(des1, des2, k=2)
    
    # Lowe's ratio test
    good_matches = []
    for match_pair in matches:
        if len(match_pair) == 2:
            m, n = match_pair
            if m.distance < 0.7 * n.distance:
                good_matches.append(m)
    
    print(f"   • 良好匹配数: {len(good_matches)}")
    
    # 创建稀疏视差图
    valid_points = []
    for m in good_matches:
        x1, y1 = kp1[m.queryIdx].pt
        x2, y2 = kp2[m.trainIdx].pt
        
        if abs(y1 - y2) <= 2:  # 极线约束
            d = x1 - x2
            if d >= 0:
                valid_points.append([x1, y1, d])
    
    if len(valid_points) < 10:
        print("⚠️  有效匹配点太少")
        return np.zeros((H, W), dtype=np.float32)
    
    valid_points = np.array(valid_points)
    print(f"   • 有效视差点: {len(valid_points)}")
    
    # 插值到全分辨率
    y_grid, x_grid = np.mgrid[0:H, 0:W]
    disp_map = griddata(valid_points[:, :2], valid_points[:, 2], 
                       (x_grid, y_grid), method='linear', fill_value=0)
    
    # 填充空洞
    mask_holes = disp_map == 0
    if np.any(mask_holes):
        disp_nn = griddata(valid_points[:, :2], valid_points[:, 2], 
                          (x_grid, y_grid), method='nearest')
        disp_map[mask_holes] = disp_nn[mask_holes]
    
    # 后处理
    disp_map = median_filter(disp_map, size=5)
    disp_map = np.maximum(disp_map, 0)
    
    # 保存结果
    pfm_path = scene / f'disp0_{tag}.pfm'
    save_pfm(pfm_path, disp_map)
    print(f"   ✅ 保存完成: {pfm_path.name}")
    
    # 可视化
    disp_vis = np.clip(disp_map, 0, np.percentile(disp_map, 95))
    plt.imsave(scene / f'disp_vis_{tag}.png', disp_vis, cmap='jet')
    
    return disp_map

# ---------- 评估函数 ---------- #
def evaluate_middlebury(scene: pathlib.Path, disp_pred, gt_available=True):
    """使用Middlebury标准评估视差图"""
    if not gt_available:
        return
    
    try:
        gt_path = scene / 'disp0GT.pfm'
        if not gt_path.exists():
            return
        
        disp_gt = load_pfm(gt_path)
        
        # 加载mask
        mask_path = scene / 'mask0nocc.png'
        if mask_path.exists():
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 0
        else:
            mask = np.ones_like(disp_gt, dtype=bool)
        
        # 计算指标
        valid = mask & (disp_gt > 0)
        if np.sum(valid) == 0:
            return
        
        error = np.abs(disp_pred[valid] - disp_gt[valid])
        
        bad_1 = np.mean(error > 1.0) * 100
        bad_2 = np.mean(error > 2.0) * 100  
        bad_4 = np.mean(error > 4.0) * 100
        mae = np.mean(error)
        rmse = np.sqrt(np.mean(error**2))
        
        print(f"   • 评估结果:")
        print(f"     - Bad 1.0: {bad_1:.2f}%")
        print(f"     - Bad 2.0: {bad_2:.2f}%")
        print(f"     - Bad 4.0: {bad_4:.2f}%")
        print(f"     - MAE: {mae:.3f}")
        print(f"     - RMSE: {rmse:.3f}")
        
    except Exception as e:
        print(f"   • 评估失败: {e}")

# ---------- CLI ---------- #
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='True Per-Pixel Dense Stereo Matching')
    parser.add_argument('--scene', type=str, required=True, help='场景目录')
    parser.add_argument('--method', choices=['true_dense', 'sparse_dense', 'sift', 'all'], 
                       default='sparse_dense', help='方法选择')
    parser.add_argument('--stride', type=int, default=8, help='稀疏采样步长')
    parser.add_argument('--max_disp', type=int, default=128, help='最大视差')
    
    args = parser.parse_args()
    
    # 全局参数更新
    MAX_DISP = args.max_disp
    
    scene = pathlib.Path(args.scene)
    
    if args.method == 'true_dense':
        disp = run_true_dense_stereo(scene)
        evaluate_middlebury(scene, disp)
    elif args.method == 'sparse_dense':
        disp = run_sparse_dense_stereo(scene, stride=args.stride)
        evaluate_middlebury(scene, disp)
    elif args.method == 'sift':
        disp = run_sift_stereo(scene)
        evaluate_middlebury(scene, disp)
    elif args.method == 'all':
        print("运行所有方法...")
        disp1 = run_sparse_dense_stereo(scene, stride=args.stride)
        evaluate_middlebury(scene, disp1)
        disp2 = run_sift_stereo(scene)
        evaluate_middlebury(scene, disp2)