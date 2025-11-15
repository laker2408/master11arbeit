# triplet_dataset.py — HardNet 对齐版（灰度 1×32×32）
import os, random
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from utils.depth_utils import load_exr, depth2pc, load_K


class TripletDS(Dataset):
    """
    GazeboRotationPatch 三元组数据集（简化版）
      - 每条样本：同一 feature 下的 (anchor=a, positive=p)，以及同/异物体的负样本 n
      - 返回：
          a_i, p_i, n_i : (1,32,32) float32  # ← 已与 HardNet 对齐（灰度 + 32×32）
          a_p, p_p, n_p : (N,3) float32
          a_has, p_has, n_has : bool
    """
    def __init__(self, root, N=512, tfm=None, intra_obj_neg=False):
        self.root = Path(root)
        self.N = N
        self.tfm = tfm
        self.intra = intra_obj_neg
        self.K = {}
        self.items = []

        # 扫描对象/特征目录并建立样本索引
        for obj in sorted(self.root.iterdir()):
            if not obj.is_dir():
                continue
            self.K[obj.name] = load_K(obj / 'camera_params.txt')
            for pt in sorted((obj / 'patch/png').iterdir()):
                if not pt.is_dir():
                    continue
                files = list(pt.glob('*.png'))
                orig = [f.name for f in files if 'rot_00_original' in f.name]
                if not orig:
                    continue
                orig = orig[0]
                rots = [f.name for f in files if f.name != orig]
                for r in rots:
                    self.items.append((obj.name, pt.name, r, orig))

        self.by_obj = {}
        for o, p, *_ in self.items:
            self.by_obj.setdefault(o, set()).add(p)
        self.obj_names = list(self.by_obj.keys())

    def __len__(self):
        return len(self.items)

    def _read(self, obj, pt, name):
        img_path = self.root / obj / 'patch/png' / pt / name
        dep_path = self.root / obj / 'patch/exr' / pt / name.replace('.png', '.exr')

        # --- 图像：与 HardNet 对齐（灰度 + 32×32 + ToTensor；不做 ImageNet Normalize） ---
        with Image.open(img_path) as im:
            # 允许外部传入自定义变换；否则使用默认的灰度 32×32
            if self.tfm:
                img = self.tfm(im)
            else:
                img = transforms.Compose([
                    transforms.Grayscale(num_output_channels=1),   # 1 通道
                    transforms.Resize((32, 32)),                   # 32×32
                    transforms.ToTensor(),                         # [0,1]
                ])(im)

        # --- 深度 → 点云（若存在） ---
        dep = load_exr(dep_path, 'Z') if dep_path.exists() else None
        pts = depth2pc(dep, self.K[obj], self.N) if dep is not None else torch.zeros(self.N, 3)
        has_depth = dep is not None

        # 形状说明：img ∈ (1,32,32); pts ∈ (N,3)
        return img, pts, has_depth

    def __getitem__(self, idx):
        obj, pt, a_name, p_name = self.items[idx]
        # anchor / positive（同一 feature）
        a_i, a_p, a_has_depth = self._read(obj, pt, a_name)
        p_i, p_p, p_has_depth = self._read(obj, pt, p_name)

        # negative：可在同物体内采（intra），或跨物体采（default）
        if self.intra:
            neg_obj = obj
            # 从同物体其它 patch 中采样
            candidates = list(self.by_obj[obj] - {pt})
            if not candidates:
                # 回退：仍取本 patch 目录里的一张其它旋转图
                neg_obj = obj
                neg_pt = pt
            else:
                neg_pt = random.choice(candidates)
        else:
            neg_obj = random.choice([o for o in self.obj_names if o != obj])
            neg_pt = random.choice(list(self.by_obj[neg_obj]))

        neg_name = random.choice(os.listdir(self.root / neg_obj / 'patch/png' / neg_pt))
        n_i, n_p, n_has_depth = self._read(neg_obj, neg_pt, neg_name)

        # 
        return a_i, p_i, n_i, a_p, p_p, n_p, a_has_depth, p_has_depth, n_has_depth
