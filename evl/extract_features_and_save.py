#!/usr/bin/env python3
# extract_features_and_save.py   (updated)

import sys, argparse
sys.path.append('/home/chen/projects/master')

import cv2
import torch
import numpy as np
from pathlib import Path
from models.descriptor_model import MultiDescriptor
from torchvision import transforms

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# ------------------- 模型加载 ------------------- #
def build_model(weights: Path, out_dim=256):
    model = MultiDescriptor(out_dim=out_dim).to(device)
    if weights and weights.exists():
        state = torch.load(weights, map_location=device)
        model.load_state_dict(state, strict=False)
        print(f"✅ weights loaded: {weights.name}")
    else:
        print("⚠️  NO weights loaded (random init) → 描述子将无区分力！")
    model.eval()
    return model

# ------------------- 图像预处理 ------------------ #
to_tensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((64, 64)),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ------------------- 关键点 / 描述子 -------------- #
def extract_keypoints(img_path, nfeatures=500):
    img  = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        print(f"❌ Cannot read image: {img_path}")
        return None, []
    sift = cv2.SIFT_create(nfeatures=nfeatures)
    kps  = sift.detect(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None)
    return img, sorted(kps, key=lambda k: -k.response)

def extract_descriptors(img, keypoints, model):
    patches, coords = [], []
    for kp in keypoints:
        x, y = kp.pt
        patch = cv2.getRectSubPix(img, (64, 64), (x, y))
        if patch.shape != (64, 64, 3):
            continue
        pt = to_tensor(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)).to(device)
        patches.append(pt)
        coords.append([x, y])

    if not patches:
        return np.zeros((0, 2), np.float32), np.zeros((0, 256), np.float32)

    patches = torch.stack(patches)              # (N,3,64,64)
    with torch.no_grad():
        desc = model(img=patches, only_branch='2d')['2d'].cpu().numpy()
    # L2 归一化
    desc /= np.linalg.norm(desc, axis=1, keepdims=True) + 1e-12
    return np.asarray(coords, np.float32), desc.astype(np.float32)

# ------------------- 批量处理文件夹 --------------- #
def process_folder(folder, model):
    print(f"\n📂  {folder.name}")
    for ppm in sorted(folder.glob("img*.ppm")):
        out_npz = ppm.with_suffix(".npz")
        if out_npz.exists():
            print(f"  🟡 Skip {out_npz.name}")
            continue
        img, kps = extract_keypoints(ppm)
        if img is None:
            continue
        xy, desc = extract_descriptors(img, kps, model)
        np.savez(out_npz, keypoints=xy, descriptors=desc)
        print(f"  ✅ Saved {out_npz.name}   N={len(xy)}")

# ------------------- main ----------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root",   default="/home/chen/projects/master/evl/vggdata",
                    help="VGG 数据集根目录")
    ap.add_argument("--weights", required=True,
                    help="MultiDescriptor *.pth 权重路径")
    ap.add_argument("--skip", nargs='*', default=["boat"],
                    help="子目录名要跳过的场景")
    args = ap.parse_args()

    model = build_model(Path(args.weights))
    root  = Path(args.root)

    for scene in sorted(root.iterdir()):
        if scene.is_dir() and scene.name not in set(args.skip):
            process_folder(scene, model)

if __name__ == "__main__":
    main()
