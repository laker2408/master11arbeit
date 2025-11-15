# newpatch_dataset.py — HardNet 对齐版（灰度 1×32×32）
# -*- coding: utf-8 -*-
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from utils.depth_utils import depth2pc  # 需已提供


def _img32_gray_tensor(im: Image.Image) -> torch.Tensor:
    """PIL.Image -> (1,32,32) tensor，灰度 + Resize + ToTensor"""
    tfm = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((32, 32)),
        transforms.ToTensor(),              # [0,1]，不做 IMNET Normalize（HardNet 内部自带 input_norm）
    ])
    return tfm(im)


def _split_of(path: Path) -> str:
    parts = set(path.resolve().parts)
    for s in ("Easy", "Medium", "Hard"):
        if s in parts:
            return s
    return "Unknown"


class NewPatchDataset(Dataset):
    """
    GazeboRotationPatch 三元组数据集（稳健版）

    三元组：
      a = before(feature_k)
      p = after_i(feature_k)         # 遍历同一 feature 下所有 after_i
      n = before(feature_j, j!=k)    # 同一物体；优先同难度；可选 hard-negative

    返回（默认图像分支 + 点云占位）：
      a_i, p_i, n_i : (1,32,32) float32   # ← 与 HardNet 对齐（灰度 + 32×32）
      a_p, p_p, n_p : (N,3) float32
      a_has, p_has, n_has : bool
      fid : int   # feature id（用于 batch 内 hard positive/negative 挖矿）
      split : str # 'Easy'|'Medium'|'Hard'

    说明：
      若在 __init__ 传入 tfm_img（PIL->Tensor），将覆盖默认图像管线（可带噪声/增强），
      但请确保输出形状仍为 (1,32,32) 以匹配 HardNet 输入。
      本版不再支持 ImageNet Normalize；避免与 HardNet 的 input_norm 叠加。 
    """

    def __init__(
        self,
        root: str,
        N: int = 512,
        seed: Optional[int] = None,
        neg_same_split: bool = True,
        hard_negative: bool = False,
        hard_topk: int = 5,          # hard-negative 从 top-k 内随机选择，避免过拟合同一 n
        tfm_img=None,                # 外部图像变换（PIL->Tensor），需输出 (1,32,32)
    ):
        self.root = Path(root).resolve()
        self.N = int(N)
        self.neg_same_split = bool(neg_same_split)
        self.hard_negative = bool(hard_negative)
        self.hard_topk = int(hard_topk)
        self.tfm_img = tfm_img
        if seed is not None:
            random.seed(seed)

        # --- 索引结构 ---
        self.object_K: Dict[Path, np.ndarray] = {}          # obj_root -> K_full (3x3)
        self.feature_info: Dict[Path, dict] = {}            # feature_dir -> {K_crop, obj_root, split, pos(u,v), patch_wh}
        self.items: List[Tuple[Path, str, str]] = []        # (feature_dir, before_name, after_name)
        self.obj_split2features: Dict[Tuple[Path, str], List[Path]] = {}  # (obj_root, split) -> [feature_dirs]

        # 1) 扫描对象目录并读取 metadata.json
        obj_dirs = [p for p in self.root.iterdir() if p.is_dir()]
        for obj in sorted(obj_dirs):
            meta_p = obj / "metadata.json"
            if not meta_p.exists():
                continue
            with open(meta_p, "r") as f:
                meta = json.load(f)

            intr = meta.get("camera_intrinsics", {})
            fx = float(intr.get("fx", 0.0)); fy = float(intr.get("fy", 0.0))
            cx = float(intr.get("cx", 0.0)); cy = float(intr.get("cy", 0.0))
            K_full = np.array([[fx, 0, cx],
                               [0, fy, cy],
                               [0,  0,  1]], dtype=np.float32)
            obj_root = obj.resolve()
            self.object_K[obj_root] = K_full

            for feat in meta.get("valid_features", []):
                pos = feat.get("position", None)
                if not (isinstance(pos, list) and len(pos) == 2):
                    continue
                u, v = float(pos[0]), float(pos[1])
                paths = feat.get("paths", {})
                for split in ("Easy", "Medium", "Hard"):
                    for rel in paths.get(split, []):
                        feat_dir = (self.root / rel).resolve()
                        if not feat_dir.is_dir():
                            continue
                        before_list = sorted([
                            x for x in feat_dir.iterdir()
                            if x.suffix == ".png" and x.name.startswith("patch_before") and "_depth" not in x.name
                        ])
                        if not before_list:
                            continue
                        try:
                            with Image.open(before_list[0]) as im0:
                                Wp, Hp = im0.size  # PIL: (W,H)
                        except Exception:
                            continue

                        x0 = u - Wp / 2.0
                        y0 = v - Hp / 2.0
                        K_crop = K_full.copy()
                        K_crop[0, 2] = K_full[0, 2] - x0
                        K_crop[1, 2] = K_full[1, 2] - y0

                        self.feature_info[feat_dir] = {
                            "K_crop": K_crop.astype(np.float32),
                            "obj_root": obj_root,
                            "split": split,
                            "pos": (u, v),
                            "patch_wh": (Wp, Hp),
                        }
                        self.obj_split2features.setdefault((obj_root, split), []).append(feat_dir)

        # 2) 每个 feature_* 目录的每一张 after_i 生成一条样本（保持 a 固定为 before）
        for feat_dir, info in sorted(self.feature_info.items(), key=lambda kv: str(kv[0])):
            files = sorted(list(feat_dir.iterdir()))
            b_imgs = [f for f in files if f.suffix == ".png" and f.name.startswith("patch_before") and "_depth" not in f.name]
            a_imgs = [f for f in files if f.suffix == ".png" and f.name.startswith("patch_after")  and "_depth" not in f.name]
            if not b_imgs or not a_imgs:
                continue
            before_name = b_imgs[0].name
            for a in a_imgs:
                self.items.append((feat_dir, before_name, a.name))

        if not self.items:
            raise RuntimeError(f"No valid triplets found under {self.root}")

        # 3) feature_dir -> fid
        self.feat2id: Dict[Path, int] = {fd: i for i, fd in enumerate(sorted(self.feature_info.keys(), key=str))}

    def __len__(self) -> int:
        return len(self.items)

    # ---------- 内部工具 ----------

    def _load_img_depth_pts(self, folder: Path, img_name: str):
        """返回 (img_t:(1,32,32), pts:(N,3), has_depth:bool)"""
        folder = folder.resolve()
        img_p = folder / img_name
        dep_p = folder / img_name.replace(".png", "_depth.png")

        with Image.open(img_p) as im:
            # 统一灰度通道；允许外部自定义 tfm_img 覆盖，但需保证输出为 (1,32,32)
            if self.tfm_img is not None:
                img_t = self.tfm_img(im)
            else:
                img_t = _img32_gray_tensor(im)

        has_depth = dep_p.exists()
        if not has_depth:
            pts = torch.zeros(self.N, 3, dtype=torch.float32)
            return img_t, pts, False

        dep = np.array(Image.open(dep_p), dtype=np.float32) / 1000.0  # mm -> m
        K_crop = self.feature_info[folder]["K_crop"]

        pts_np = depth2pc(dep, K_crop, self.N)
        pts = pts_np if isinstance(pts_np, torch.Tensor) else torch.from_numpy(np.asarray(pts_np))
        pts = pts.to(dtype=torch.float32)

        # 容错与采样/补齐
        if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
            pts = torch.zeros(self.N, 3, dtype=torch.float32)
        elif pts.shape[0] > self.N:
            idx = torch.randperm(pts.shape[0])[:self.N]
            pts = pts[idx]
        elif pts.shape[0] < self.N:
            rep = (self.N + pts.shape[0] - 1) // pts.shape[0]
            pts = pts.repeat((rep, 1))[:self.N]

        return img_t, pts, True

    def _candidates_same_object(self, feat_dir: Path) -> List[Path]:
        info = self.feature_info[feat_dir]
        obj_root = info["obj_root"]
        split = info["split"]

        if self.neg_same_split:
            pool = list(self.obj_split2features.get((obj_root, split), []))
        else:
            pool = []
            for s in ("Easy", "Medium", "Hard"):
                pool.extend(self.obj_split2features.get((obj_root, s), []))
        pool = [p for p in pool if p != feat_dir]
        if pool:
            return pool

        # 回退：同物体其它 split
        all_pool = []
        for s in ("Easy", "Medium", "Hard"):
            all_pool.extend(self.obj_split2features.get((obj_root, s), []))
        return [p for p in all_pool if p != feat_dir]

    def _pick_negative_feature(self, feat_dir: Path) -> Path:
        pool = self._candidates_same_object(feat_dir)
        if not pool:
            raise RuntimeError(f"No negative candidates for {feat_dir}")

        if not self.hard_negative:
            return random.choice(pool)

        # hard-negative: 全图坐标最近的 top-k 中随机取 1，避免 n 恒定
        k = max(1, min(self.hard_topk, len(pool)))
        u0, v0 = self.feature_info[feat_dir]["pos"]
        scored = []
        for q in pool:
            uq, vq = self.feature_info[q]["pos"]
            d2 = (u0 - uq) ** 2 + (v0 - vq) ** 2
            scored.append((d2, q))
        scored.sort(key=lambda x: x[0])
        return random.choice([q for _, q in scored[:k]])

    # ---------- PyTorch 接口 ----------

    def __getitem__(self, idx: int):
        feat_dir, before_name, after_name = self.items[idx]

        # anchor & positive
        a_i, a_p, a_has = self._load_img_depth_pts(feat_dir, before_name)
        p_i, p_p, p_has = self._load_img_depth_pts(feat_dir, after_name)

        # negative（同物体，优先同难度）
        neg_feat = self._pick_negative_feature(feat_dir)
        neg_before_list = sorted([
            x for x in neg_feat.iterdir()
            if x.suffix == ".png" and x.name.startswith("patch_before") and "_depth" not in x.name
        ])
        if not neg_before_list:
            neg_before_list = sorted([
                x for x in neg_feat.iterdir()
                if x.suffix == ".png" and x.name.startswith("patch_after") and "_depth" not in x.name
            ])
            if not neg_before_list:
                raise RuntimeError(f"No images found in negative feature dir: {neg_feat}")

        neg_name = neg_before_list[0].name
        n_i, n_p, n_has = self._load_img_depth_pts(neg_feat, neg_name)

        fid = self.feat2id[feat_dir]
        split = self.feature_info[feat_dir]["split"]

        return a_i, p_i, n_i, a_p, p_p, n_p, a_has, p_has, n_has, fid, split
