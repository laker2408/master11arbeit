import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
import argparse


def display_features(file1, imf1, dx=0, dy=0):
    """
    显示 affine 椭圆区域
    """
    if not os.path.isfile(file1) or not os.path.isfile(imf1):
        print(f"[跳过] 文件不存在: {file1} 或 {imf1}")
        return

    feat, nb, dim = loadFeatures(file1)
    img = cv2.imread(imf1)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(8, 8))
    plt.imshow(img)
    ax = plt.gca()

    for c in range(nb):
        A = np.array([[feat[2, c], feat[3, c]],
                      [feat[3, c], feat[4, c]]])
        x0, y0 = feat[0, c] + dx, feat[1, c] + dy
        draw_ellipse(ax, A, x0, y0, color='y')

    plt.title(os.path.basename(file1))
    plt.axis('off')
    plt.tight_layout()
    plt.show()


def draw_ellipse(ax, M, x, y, color='y'):
    try:
        vals, vecs = np.linalg.eigh(M)
        if np.any(vals <= 0):
            return
        order = vals.argsort()[::-1]
        vals, vecs = vals[order], vecs[:, order]
        theta = np.arctan2(vecs[1, 0], vecs[0, 0])
        l1 = 1. / np.sqrt(vals[0])
        l2 = 1. / np.sqrt(vals[1])

        t = np.linspace(0, 2 * np.pi, 100)
        ellipse = np.array([l1 * np.cos(t), l2 * np.sin(t)])
        R = np.array([[np.cos(theta), -np.sin(theta)],
                      [np.sin(theta), np.cos(theta)]])
        ellipse_rot = R @ ellipse
        ax.plot(ellipse_rot[0] + x, ellipse_rot[1] + y, color=color, linewidth=1.5)
    except:
        pass


def loadFeatures(path):
    with open(path, 'r') as f:
        lines = f.readlines()
    dim = int(float(lines[0].strip()))
    if dim == 1:
        dim = 0
    nb = int(lines[1].strip())

    data = []
    for line in lines[2:]:
        if line.strip() == "":
            continue
        data.append([float(x) for x in line.strip().split()])
    feat = np.array(data).T
    return feat, nb, dim


def batch_display(dataset_root, scene=None):
    """
    批量展示 .regions
    """
    scenes = [scene] if scene else sorted(os.listdir(dataset_root))
    for sc in scenes:
        scene_dir = os.path.join(dataset_root, sc)
        if not os.path.isdir(scene_dir):
            continue
        for i in range(1, 7):
            reg_file = os.path.join(scene_dir, f"img{i}.regions")
            img_file = os.path.join(scene_dir, f"img{i}.ppm")
            if os.path.isfile(reg_file) and os.path.isfile(img_file):
                print(f"[显示] {reg_file}")
                display_features(reg_file, img_file)
            else:
                print(f"[缺失] {reg_file} 或 {img_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True,
                        help="路径，如 /home/chen/projects/master/evl/vggdata")
    parser.add_argument("--scene", type=str, default=None,
                        help="可选，只显示某个 scene（如 boat）")
    args = parser.parse_args()
    batch_display(args.dataset, args.scene)
