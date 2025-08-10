#!/usr/bin/env python3
"""
dense_stereo_sift.py
使用 OpenCV SIFT 特征匹配生成稀疏视差图，再插值为稠密视差图
结果保存为 disp0_sift.pfm + disp_vis_sift.png，并建立软链 disp0.pfm
"""

import os, sys, cv2, torch, pathlib, argparse
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

# ---------- PFM 保存 ---------- #
def save_pfm(path, img):
    img = np.flipud(img.astype(np.float32))
    with open(path, 'wb') as f:
        f.write(b'Pf\n')
        f.write(f"{img.shape[1]} {img.shape[0]}\n".encode())
        f.write(b'-1.0\n')
        img.tofile(f)

# ---------- 主流程 ---------- #
def run_sift_stereo(scene: pathlib.Path, tag='sift'):

    # 1. 读取图像
    imgL = cv2.imread(str(scene / 'im0.png'), cv2.IMREAD_GRAYSCALE)
    imgR = cv2.imread(str(scene / 'im1.png'), cv2.IMREAD_GRAYSCALE)
    H, W = imgL.shape
    print(f"▶ {scene.name}  {W}×{H}")

    # 2. SIFT 特征提取
    sift = cv2.SIFT_create(nfeatures=2000)
    kp1, des1 = sift.detectAndCompute(imgL, None)
    kp2, des2 = sift.detectAndCompute(imgR, None)

    # 3. BF 匹配 + ratio test
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des1, des2, k=2)

    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)

    print(f"   • 有效匹配数: {len(good)}")

    if len(good) < 10:
        print("匹配数太少，跳过该场景")
        return

    # 4. 构建稀疏视差图
    disp_sparse = np.zeros_like(imgL, dtype=np.float32)
    mask = np.zeros_like(imgL, dtype=np.uint8)

    for m in good:
        x1, y1 = map(int, kp1[m.queryIdx].pt)
        x2, y2 = map(int, kp2[m.trainIdx].pt)
        if 0 <= x1 < W and 0 <= y1 < H and abs(y1 - y2) < 2:
            disp = x1 - x2
            if disp > 0:  # 合法视差
                disp_sparse[y1, x1] = disp
                mask[y1, x1] = 255

    # 5. 插值填充
    disp_dense = cv2.inpaint(disp_sparse, mask, 3, cv2.INPAINT_NS)

    # 6. 保存视差图
    pfm_path = scene / f'disp0_{tag}.pfm'
    save_pfm(pfm_path, disp_dense)
    print(f"   ✅ saved {pfm_path.name}")

    # 建立软链 disp0.pfm
    symlink = scene / 'disp0.pfm'
    if symlink.exists() or symlink.is_symlink():
        symlink.unlink()
    symlink.symlink_to(pfm_path.name)

    # 可视化图像
    plt.imsave(scene / f'disp_vis_{tag}.png', disp_dense, cmap='jet')

# ---------- CLI ---------- #
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', required=True, help='场景目录')
    ap.add_argument('--tag', default='sift', help='保存文件后缀')
    args = ap.parse_args()
    run_sift_stereo(pathlib.Path(args.scene), args.tag)
