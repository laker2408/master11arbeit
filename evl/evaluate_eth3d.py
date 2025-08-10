#!/usr/bin/env python3
# coding: utf-8
"""
纯 Python 复刻 ETH3D stereo metrics（支持 sparse GT）
"""
import argparse, math
import numpy as np
import imageio.v3 as iio
import cv2                                       # 只用来读 PNG mask

# ---------- PFM I/O ---------- #
def read_pfm(path):
    with open(path, "rb") as f:
        head = f.readline().decode().rstrip()
        assert head == "Pf", f"Not a gray PFM: {path}"
        W, H = map(int, f.readline().decode().split())
        scale = float(f.readline().decode().strip())
        data = np.fromfile(f, "<f4" if scale < 0 else ">f4")
    data = np.reshape(data, (H, W))[::-1]        # 上下翻转
    return data

# ---------- metric ---------- #
def compute_metrics(pred, gt, mask, only_nocc):
    finite_gt = np.isfinite(gt)
    if only_nocc: valid = finite_gt & (mask == 255)
    else:         valid = finite_gt

    if valid.sum() == 0:                        # 没有可评像素
        return dict(bad05=1, bad1=1, bad2=1, bad4=1,
                    avgerr=np.inf, rms=np.inf, cov=0)

    err = np.abs(pred[valid] - gt[valid])
    return dict(
        bad05 = (err > .5 ).mean(),
        bad1  = (err > 1.0).mean(),
        bad2  = (err > 2.0).mean(),
        bad4  = (err > 4.0).mean(),
        avgerr= err.mean(),
        rms   = math.sqrt((err**2).mean()),
        cov   = valid.mean()
    )

def show(name, m):
    print(f"[{name}]  coverage={m['cov']:.3f}  "
          f"bad@0.5={m['bad05']:.3f}  bad@1={m['bad1']:.3f}  "
          f"bad@2={m['bad2']:.3f}  bad@4={m['bad4']:.3f}  "
          f"avg={m['avgerr']:.3f}  rms={m['rms']:.3f}")

def main(args):
    pred = read_pfm(args.pred)
    gt   = read_pfm(args.gt)
    mask = cv2.imread(args.mask, cv2.IMREAD_GRAYSCALE)

    assert pred.shape == gt.shape == mask.shape, "尺寸不匹配"

    show("Non-occluded", compute_metrics(pred, gt, mask, only_nocc=True))
    show("All pixels ", compute_metrics(pred, gt, mask, only_nocc=False))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pred", required=True, help="pred_disp.pfm")
    p.add_argument("--gt",   required=True, help="disp0GT.pfm")
    p.add_argument("--mask", required=True, help="mask0nocc.png")
    main(p.parse_args())
