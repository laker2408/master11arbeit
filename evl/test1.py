#!/usr/bin/env python3
import cv2
import numpy as np
import argparse
import os

def save_pfm(filename, image):
    with open(filename, 'wb') as f:
        f.write(b'Pf\n')
        f.write(f"{image.shape[1]} {image.shape[0]}\n".encode())
        f.write(b'-1\n')
        image[::-1].astype(np.float32).tofile(f)

def compute_disp_map(img0, img1, method='SIFT', dmax=128):
    if method == 'SIFT':
        detector = cv2.SIFT_create()
        norm = cv2.NORM_L2
    elif method == 'ORB':
        detector = cv2.ORB_create()
        norm = cv2.NORM_HAMMING
    else:
        raise ValueError("Only SIFT and ORB supported")

    kp0, des0 = detector.detectAndCompute(img0, None)
    kp1, des1 = detector.detectAndCompute(img1, None)

    bf = cv2.BFMatcher(norm)
    matches = bf.knnMatch(des0, des1, k=2)

    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append((kp0[m.queryIdx].pt, kp1[m.trainIdx].pt))

    disp = np.zeros(img0.shape, dtype=np.float32)

    for (x0, y0), (x1, y1) in good:
        x0, y0, x1, y1 = map(int, [x0, y0, x1, y1])
        if y0 == y1 and 0 <= x0 < img0.shape[1] and 0 <= x1 < img1.shape[1]:
            d = x0 - x1
            if 0 <= d <= dmax:
                disp[y0, x0] = d

    return disp

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--img0', required=True)
    parser.add_argument('--img1', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--method', choices=['SIFT', 'ORB'], default='SIFT')
    parser.add_argument('--dmax', type=int, default=128)
    args = parser.parse_args()

    gray0 = cv2.imread(args.img0, cv2.IMREAD_GRAYSCALE)
    gray1 = cv2.imread(args.img1, cv2.IMREAD_GRAYSCALE)

    disp = compute_disp_map(gray0, gray1, method=args.method, dmax=args.dmax)
    save_pfm(args.out, disp)
    print(f"✅ {args.method} disparity saved to {args.out}")
