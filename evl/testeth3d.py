#!/usr/bin/env python3
# coding: utf-8
"""
生成 ETH3D two-view 任务的稠密视差，并保存为 .pfm
"""
import os, sys, math, argparse
import numpy as np
import torch, torch.nn.functional as F
import imageio.v3 as iio
from torchvision import transforms
sys.path.append(os.path.abspath(os.path.join(__file__, "..", "..")))  # master 根目录
from models.descriptor_model import MultiDescriptor        # ← 你的模型文件

# ---------- 工具 ---------- #
def load_image(path):
    img = iio.imread(path).astype(np.float32) / 255.0
    t = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406],
                             std =[0.229,0.224,0.225])
    ])
    return t(img).unsqueeze(0)                              # (1,3,H,W)

def write_pfm(path, data: np.ndarray):
    H, W = data.shape
    with open(path, "wb") as f:
        f.write(b"Pf\n")
        f.write(f"{W} {H}\n".encode())
        f.write(b"-1\n")                                    # little-endian
        # PFM 从下往上写，所以先翻转
        data[::-1].astype(np.float32).tofile(f)

# ---------- 把 fc2d ⇢ 1×1 卷积，生成稠密描述图 ---------- #
@torch.no_grad()
def dense_descriptor(model: MultiDescriptor, img: torch.Tensor):
    feat = model.backbone(img)                              # (1,512,h,w)

    # 把 (512→512) 和 (512→out_dim) 两个 Linear 换成 conv1x1
    w1, b1 = model.fc2d[0].weight, model.fc2d[0].bias
    w2, b2 = model.fc2d[2].weight, model.fc2d[2].bias
    h1 = F.relu( F.conv2d(feat,  w1.view(512,512,1,1), b1) )
    desc = F.conv2d( h1, w2.view(-1,512,1,1), b2 )          # (1,C,h,w)
    desc = F.normalize(desc[0], dim=0)                      # (C,h,w)
    return desc                                             # 不上采样，后面再说

# ---------- 逐行搜索得到视差 ---------- #
def stereo_match(descL, descR, d_max=128):
    C, h, w = descL.shape
    disp = torch.zeros((h, w), dtype=torch.float32, device=descL.device)

    # 余弦相似度 = 点积 (特征已归一化)
    for y in range(h):
        rowL = descL[:, y, :].T                 # (w,C)
        rowR = descR[:, y, :].T                 # (w,C)
        # 右图累加一个 d_max 的移位窗口构成 (w, d_max, C)
        for d in range(d_max):
            if d == 0: sim = (rowL * rowR).sum(-1, keepdim=True)
            else:
                pad = torch.zeros((d, C), device=rowL.device)
                rowR_shift = torch.cat([pad, rowR[:-d]], dim=0)
                sim_d = (rowL * rowR_shift).sum(-1, keepdim=True)
                sim = torch.cat([sim, sim_d], dim=1)        # (w, d+1)
        best = sim.argmax(1)
        disp[y] = best
    return disp.cpu().numpy()

# ---------- 主函数 ---------- #
def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 1) 模型
    model = MultiDescriptor(use_steerer=False)              # 只要 2-D 分支
    ckpt = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict({k.replace("module.",""):v for k,v in ckpt["state_dict"].items()},
                          strict=False)
    model.eval().to(device)

    # 2) 读图、提描述子
    imgL = load_image(args.img0).to(device)
    imgR = load_image(args.img1).to(device)

    with torch.inference_mode():
        descL = dense_descriptor(model, imgL)
        descR = dense_descriptor(model, imgR)

    # desc 的分辨率是 backbone 的下采样 32 ×，先插值回原图
    H, W = imgL.shape[-2:]
    descL = F.interpolate(descL.unsqueeze(0), size=(H, W), mode="bilinear",
                          align_corners=False)[0]
    descR = F.interpolate(descR.unsqueeze(0), size=(H, W), mode="bilinear",
                          align_corners=False)[0]

    # 3) 匀速逐行匹配
    print(f"Computing disparity {W}×{H}, d_max={args.dmax} ...")
    disp = stereo_match(descL, descR, d_max=args.dmax)
    write_pfm(args.out, disp)
    print("✔ disparity saved to:", args.out)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--img0", required=True, help="left image path (im0.png)")
    p.add_argument("--img1", required=True, help="right image path (im1.png)")
    p.add_argument("--ckpt", required=True, help="MultiDescriptor checkpoint (.pth)")
    p.add_argument("--out",  required=True, help="output pred_disp.pfm path")
    p.add_argument("--dmax", type=int, default=128)
    args = p.parse_args()
    main(args)
