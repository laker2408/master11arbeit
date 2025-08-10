import sys
sys.path.append('/home/chen/projects/master')

import cv2
import torch
import numpy as np
from pathlib import Path
from models.descriptor_model import MultiDescriptor
from torchvision import transforms
from sklearn.neighbors import NearestNeighbors

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 加载模型
model = MultiDescriptor(out_dim=256).to(device)
model.eval()

# 图像预处理
to_tensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((64, 64)),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

def extract_keypoints(img_path, nfeatures=500):
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    sift = cv2.SIFT_create(nfeatures=nfeatures)
    keypoints = sift.detect(gray, None)
    keypoints = sorted(keypoints, key=lambda x: -x.response)
    return img, keypoints

def extract_descriptors(img, keypoints):
    patches = []
    coords = []

    for kp in keypoints:
        x, y = kp.pt
        patch = cv2.getRectSubPix(img, (64, 64), (x, y))
        if patch.shape != (64, 64, 3):
            continue
        patch_rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)
        patch_tensor = to_tensor(patch_rgb).to(device)
        patches.append(patch_tensor)
        coords.append([x, y])

    if len(patches) == 0:
        return np.zeros((0, 2)), np.zeros((0, 256))

    patches = torch.stack(patches)
    with torch.no_grad():
        output = model(img=patches, only_branch='2d')
        descriptors = output['2d'].cpu().numpy()

    return np.array(coords), descriptors

def match_descriptors(desc1, desc2, ratio=0.8):
    """KNN + ratio test"""
    nn = NearestNeighbors(n_neighbors=2, algorithm='auto').fit(desc2)
    distances, indices = nn.kneighbors(desc1, 2)
    
    matches = []
    for i, (d1, d2) in enumerate(distances):
        if d1 < ratio * d2:
            matches.append((i, indices[i, 0]))
    return np.array(matches)

def main():
    img1_path = "/home/chen/projects/master/evl/vggdata/trees/img1.ppm"
    img2_path = "/home/chen/projects/master/evl/vggdata/trees/img2.ppm"

    print("🔍 Extracting features...")
    img1, kp1 = extract_keypoints(img1_path)
    img2, kp2 = extract_keypoints(img2_path)

    coords1, desc1 = extract_descriptors(img1, kp1)
    coords2, desc2 = extract_descriptors(img2, kp2)

    print(f"Image 1: {len(coords1)} keypoints, Image 2: {len(coords2)} keypoints")

    print("🔗 Matching descriptors...")
    matches = match_descriptors(desc1, desc2, ratio=0.8)
    print(f"✅ Matched {len(matches)} pairs")

    # 可视化
    match_vis = []
    for m in matches:
        pt1 = tuple(np.round(coords1[m[0]]).astype(int))
        pt2 = tuple(np.round(coords2[m[1]]).astype(int))
        match_vis.append(cv2.DMatch(_queryIdx=m[0], _trainIdx=m[1], _distance=0))

    img_out = cv2.drawMatches(
        cv2.cvtColor(img1, cv2.COLOR_BGR2RGB), [cv2.KeyPoint(x=float(x), y=float(y), size=1) for x, y in coords1],
        cv2.cvtColor(img2, cv2.COLOR_BGR2RGB), [cv2.KeyPoint(x=float(x), y=float(y), size=1) for x, y in coords2],
        match_vis, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)


    out_path = "match_img1_img2.jpg"
    cv2.imwrite(out_path, cv2.cvtColor(img_out, cv2.COLOR_RGB2BGR))
    print(f"💾 Match visualization saved to: {out_path}")

if __name__ == "__main__":
    main()
