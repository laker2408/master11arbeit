#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


def _any_ext(path_noext: Path, exts=(".png", ".ppm", ".jpg", ".jpeg")) -> Optional[Path]:
    for e in exts:
        p = path_noext.with_suffix(e)
        if p.exists():
            return p
    return None


class HPatchesTripletFromSplit(Dataset):
    """
    HPatches Triplet Dataset from split JSON.
    - 支持 split_key ∈ {'a','b','c','illum','view','full'}
    - 支持 part ∈ {'train','test'}
    - 支持 pair_kinds: ('illum',), ('view',) 或 ('illum','view')
    - 兼容两种命名：
        * ref + e1..e5
        * 1..6 （视为 ref=1，pos=2..6）
    - 随机 (row, col) 网格裁 65×65，a/p 用同一格；n 来自其它序列的任意格
    """
    PATCH_SZ = 65

    def __init__(
        self,
        root: Union[str, Path],
        splits_json: Union[str, Path],
        *,
        split_key: str = "a",
        part: str = "train",
        pair_kinds: Tuple[str, ...] = ("illum", "view"),
        max_idx: int = 50,  # 限制最多使用的行数（行上限）
        tfm: Optional[transforms.Compose] = None,
        verbose: bool = True,
    ):
        super().__init__()
        self.root = Path(root)
        self.tfm = tfm if tfm is not None else transforms.ToTensor()
        self.max_rows = max_idx
        self.verbose = verbose

        # ---- 读取 splits.json ----
        with open(splits_json, "r") as f:
            splits: Dict[str, Dict[str, List[str]]] = json.load(f)

        if split_key not in splits:
            raise KeyError(f"[HPatchesSplit] split_key '{split_key}' 不在 JSON 中。")

        if part not in ("train", "test"):
            raise KeyError(f"[HPatchesSplit] part 必须是 'train' 或 'test'，收到：{part}")

        # 允许的序列名集合
        allow_names = set(splits[split_key][part])

        # 根据 pair_kinds 过滤 i_* / v_*
        def _kind_ok(name: str) -> bool:
            if name.startswith("i_"):
                return "illum" in pair_kinds
            if name.startswith("v_"):
                return "view" in pair_kinds
            # 若某些列表里没有前缀，也放过，后续以文件命名判断
            return True

        # 找到实际存在的序列目录
        all_dirs = [d for d in self.root.glob("*") if d.is_dir()]
        self.seq_dirs: List[Path] = sorted(
            d for d in all_dirs if (d.name in allow_names) and _kind_ok(d.name)
        )
        if len(self.seq_dirs) == 0:
            raise RuntimeError(f"[HPatchesSplit] 在 {self.root} 下未找到任何匹配 {split_key}/{part} 的序列目录。")

        # ---- 为每个序列构建 (ref, pos) 列表 ----
        pairs: List[Tuple[Path, Path]] = []
        for seq in self.seq_dirs:
            pairs.extend(self._collect_pairs_for_sequence(seq))
        if len(pairs) == 0:
            raise RuntimeError("[HPatchesSplit] 未能从所选划分构建 (ref,pos) 配对，请检查文件命名/后缀。")

        self.pairs = pairs

        # ---- 缓存每张图的网格尺寸 (rows, cols) ----
        self.size_cache: Dict[Path, Tuple[int, int]] = {}
        uniq_paths = {p for ab in self.pairs for p in ab}
        for img_path in uniq_paths:
            try:
                with Image.open(img_path) as im:
                    w, h = im.size
                rows = h // self.PATCH_SZ
                cols = w // self.PATCH_SZ
            except Exception:
                rows, cols = 0, 0
            self.size_cache[img_path] = (rows, cols)

        # 过滤掉网格为 0 的坏配对
        self.pairs = [
            (a, b) for a, b in self.pairs
            if self.size_cache.get(a, (0, 0))[0] > 0 and self.size_cache.get(a, (0, 0))[1] > 0
            and self.size_cache.get(b, (0, 0))[0] > 0 and self.size_cache.get(b, (0, 0))[1] > 0
        ]
        if len(self.pairs) == 0:
            raise RuntimeError("[HPatchesSplit] 所有配对无有效网格。检查 PATCH_SZ 与图片尺寸。")

        # 为负样本采样准备：每个序列的所有图片
        self.seq_to_imgs: Dict[Path, List[Path]] = {}
        for seq in self.seq_dirs:
            imgs = []
            for stem in ("ref", "e1", "e2", "e3", "e4", "e5", "1", "2", "3", "4", "5", "6"):
                p = _any_ext(seq / stem)
                if p is not None:
                    imgs.append(p)
            # 再兜底找其它扩展名
            if not imgs:
                imgs = list(sorted(seq.glob("*.png"))) + list(sorted(seq.glob("*.ppm"))) \
                       + list(sorted(seq.glob("*.jpg"))) + list(sorted(seq.glob("*.jpeg")))
            if imgs:
                self.seq_to_imgs[seq] = imgs

        if verbose:
            n_i = sum(1 for d in self.seq_dirs if d.name.startswith("i_"))
            n_v = sum(1 for d in self.seq_dirs if d.name.startswith("v_"))
            print(f"[HPatchesSplit] split={split_key} part={part} | seq={len(self.seq_dirs)} (i_:{n_i}, v_:{n_v}) | pairs={len(self.pairs)}")

    # ---------- 辅助：收集一个序列的 (ref,pos) ----------
    def _collect_pairs_for_sequence(self, seq: Path) -> List[Tuple[Path, Path]]:
        pairs: List[Tuple[Path, Path]] = []

        # 方案1：ref + e1..e5
        ref = _any_ext(seq / "ref")
        e_list = []
        if ref is not None:
            for i in range(1, 6):
                p = _any_ext(seq / f"e{i}")
                if p is not None:
                    e_list.append(p)

        # 方案2：1..6
        if ref is None or len(e_list) == 0:
            nums = {}
            for k in range(1, 7):
                p = _any_ext(seq / str(k))
                if p is not None:
                    nums[k] = p
            if 1 in nums:
                ref = nums[1]
                e_list = [nums[k] for k in range(2, 7) if k in nums]

        for p in e_list:
            pairs.append((ref, p))
        return pairs

    # ---------- Dataset 接口 ----------
    def __len__(self) -> int:
        return len(self.pairs)

    def _crop(self, img: Image.Image, row: int, col: int) -> Image.Image:
        y0 = row * self.PATCH_SZ
        x0 = col * self.PATCH_SZ
        return img.crop((x0, y0, x0 + self.PATCH_SZ, y0 + self.PATCH_SZ))

    def __getitem__(self, idx: int):
        ref_path, pos_path = self.pairs[idx]

        rows_ref, cols_ref = self.size_cache[ref_path]
        rows_pos, cols_pos = self.size_cache[pos_path]
        rows = min(rows_ref, rows_pos, self.max_rows)
        cols = min(cols_ref, cols_pos)

        # 随机对齐 (row, col)
        row = random.randint(0, rows - 1)
        col = random.randint(0, cols - 1)

        # 裁 a/p
        with Image.open(ref_path) as aimg:
            aimg = aimg.convert("RGB")
            a_patch = self._crop(aimg, row, col)
        with Image.open(pos_path) as pimg:
            pimg = pimg.convert("RGB")
            p_patch = self._crop(pimg, row, col)

        # 负样本：其它序列任意图任意格
        n_patch = None
        candidates = [s for s in self.seq_dirs if s != ref_path.parent]
        for _ in range(50):
            if not candidates:
                break
            neg_seq = random.choice(candidates)
            neg_imgs = self.seq_to_imgs.get(neg_seq, [])
            if not neg_imgs:
                continue
            neg_path = random.choice(neg_imgs)
            rneg, cneg = self.size_cache.get(neg_path, (0, 0))
            if rneg == 0 or cneg == 0:
                continue
            rneg = min(rneg, self.max_rows)
            nr = random.randint(0, rneg - 1)
            nc = random.randint(0, cneg - 1)
            try:
                with Image.open(neg_path) as nimg:
                    nimg = nimg.convert("RGB")
                    n_patch = self._crop(nimg, nr, nc)
                break
            except Exception:
                continue

        if n_patch is None:
            # 兜底：随机噪声（避免纯黑）
            arr = np.random.randint(0, 256, (self.PATCH_SZ, self.PATCH_SZ, 3), np.uint8)
            n_patch = Image.fromarray(arr, "RGB")

        # 交给传入的 tfm（含 ToTensor/Normalize 等）
        a = self.tfm(a_patch) if self.tfm else transforms.ToTensor()(a_patch)
        p = self.tfm(p_patch) if self.tfm else transforms.ToTensor()(p_patch)
        n = self.tfm(n_patch) if self.tfm else transforms.ToTensor()(n_patch)
        return a, p, n
