import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from torchvision import transforms

# 导入你自己的模型
import sys
sys.path.append('/home/chen/projects/master')
from models.descriptor_model import MultiDescriptor

# ───────── 配置 ─────────
PATCH_SIZE = 64
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
IMG_DIR = '/home/chen/projects/master/evl/middlebury/artroom1'
IMG1_PATH = os.path.join(IMG_DIR, 'im0.png')
IMG2_PATH = os.path.join(IMG_DIR, 'im1.png')
MODEL_PATH = '/home/chen/projects/model_2d_standard.pth'  # 修改为你的模型路径

# ───────── 图像预处理 ─────────
# 灰度 → 3 通道 → Tensor → Resize
transform = transforms.Compose([
    transforms.Lambda(lambda x: cv2.cvtColor(x, cv2.COLOR_GRAY2RGB)),  # 👈 添加这一行
    transforms.ToTensor(),
    transforms.Resize((PATCH_SIZE, PATCH_SIZE)),
    transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
])


model = MultiDescriptor()
ckpt = torch.load(MODEL_PATH, map_location=device)
state_dict = ckpt['state_dict']

# ✅ 去掉多卡训练的 module 前缀
new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
model.load_state_dict(new_state_dict)

model.to(device).eval()



# ───────── 提取 keypoints 和 patches ─────────
def extract_keypoints_and_patches(img_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    sift = cv2.SIFT_create()
    keypoints = sift.detect(img, None)
    patches = []

    for kp in keypoints:
        x, y = int(kp.pt[0]), int(kp.pt[1])
        size = int(kp.size // 2)
        x1, y1 = x - size, y - size
        x2, y2 = x + size, y + size

        if x1 < 0 or y1 < 0 or x2 > img.shape[1] or y2 > img.shape[0]:
            continue

        patch = img[y1:y2, x1:x2]
        if patch.shape[0] <= 5 or patch.shape[1] <= 5:
            continue
        patch = transform(patch).unsqueeze(0)  # [1, 1, 64, 64]
        patches.append((kp, patch))

    keypoints = [kp for kp, _ in patches]
    if not patches:
        return [], None, img
    patches_tensor = torch.cat([ptch for _, ptch in patches], dim=0)
    return keypoints, patches_tensor, img

# ───────── 提取描述子 ─────────
def extract_descriptors(patches_tensor):
    with torch.no_grad():
        patches_tensor = patches_tensor.to(device)
        dummy_pts = torch.zeros((patches_tensor.size(0), 512, 3)).to(device)
        descs = model(patches_tensor, dummy_pts)['2d']  # 只用 2d
        return descs.cpu().numpy()

# ───────── 匹配器 ─────────
def match_descriptors(desc1, desc2):
    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(desc1, desc2, k=2)
    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)
    return good

# ───────── 可视化 ─────────
def draw_matches(img1, kp1, img2, kp2, matches, save_path="matched_artroom1.png"):
    matched_img = cv2.drawMatches(img1, kp1, img2, kp2, matches, None,
                                  flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    
    # 保存图像（用 OpenCV，确保是 BGR）
    cv2.imwrite(save_path, matched_img)
    print(f"✅ 匹配图已保存为: {save_path}")

    # 同时显示（如在 Jupyter 环境）
    plt.figure(figsize=(14, 7))
    plt.imshow(cv2.cvtColor(matched_img, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.title(f'Matched Keypoints: {len(matches)}')
    plt.show()

# ───────── 主流程 ─────────
def main():
    kp1, pt1, img1 = extract_keypoints_and_patches(IMG1_PATH)
    kp2, pt2, img2 = extract_keypoints_and_patches(IMG2_PATH)

    if pt1 is None or pt2 is None:
        print("❌ 未成功提取 patch，请检查图像或 SIFT 参数")
        return

    desc1 = extract_descriptors(pt1)
    desc2 = extract_descriptors(pt2)

    matches = match_descriptors(desc1, desc2)
    print(f"✅ 匹配成功: {len(matches)} 个 keypoints")
    draw_matches(img1, kp1, img2, kp2, matches)
    
    # quick check: y 坐标差值
    y0 = np.array([kp1[m.queryIdx].pt[1] for m in matches])
    y1 = np.array([kp2[m.trainIdx].pt[1] for m in matches])
    y_diff = np.abs(y0 - y1)

    print(f"✅ Quick Check: 平均 y 差: {np.mean(y_diff):.2f} px")
    print(f"最大 y 差: {np.max(y_diff):.2f} px")
    print(f"y 差 > 1.0 px 的点数: {(y_diff > 1.0).sum()} / {len(matches)}")

if __name__ == "__main__":
    main()
