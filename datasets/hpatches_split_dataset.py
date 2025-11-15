# -*- coding: utf-8 -*-
import json, random
from pathlib import Path
from typing import List, Tuple, Union, Iterable, Optional
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class HPatchesTripletFromSplit(Dataset):
    PATCH_SZ = 65
    _DEFAULT_MAX_IDX = 50

    def __init__(self, root: Union[str, Path], splits_json: Union[str, Path],
                 *, split_key: str = 'full', part: str = 'test',
                 pair_kinds: Iterable[str] = ('illum',),  # 'illum' | 'view' | ('illum','view')
                 max_idx: Optional[int] = None, tfm=None):
        super().__init__()
        self.root = Path(root)
        self.tfm  = tfm if tfm else transforms.ToTensor()
        self.MAX_IDX = max_idx if max_idx is not None else self._DEFAULT_MAX_IDX
        self.pair_kinds = tuple(pair_kinds)

        with open(splits_json, 'r') as f:
            splits = json.load(f)
        if split_key not in splits:
            raise KeyError(f"bad split_key: {split_key}")

        entry = splits[split_key]
        # 兼容：a/b/c 含 train/test；full/illum/view 可能只有 test
        if isinstance(entry, dict):
            if part in entry:
                allowed_list = entry[part]
            else:
                # 没有你请求的 part：兜底用 'test'，再兜底用 'train'
                allowed_list = entry.get('test', entry.get('train', []))
        elif isinstance(entry, list):
            allowed_list = entry
        else:
            raise ValueError(f"unexpected splits entry type for key '{split_key}': {type(entry)}")

        allowed = set(allowed_list)
        self.seq_dirs: List[Path] = [d for d in sorted(self.root.glob('*'))
                                     if d.is_dir() and d.name in allowed]
        if not self.seq_dirs:
            raise RuntimeError(f"no sequences resolved for {split_key}/{part}")

        self.data: List[Tuple[Path, Path]] = []
        for seq in self.seq_dirs:
            ref = seq/'ref.png'
            if not ref.exists(): continue

            if 'illum' in self.pair_kinds:
                for i in range(1, 6):
                    p = seq/f"e{i}.png"
                    if p.exists(): self.data.append((ref, p))
            if 'view' in self.pair_kinds:
                for i in range(1, 6):
                    p = seq/f"v{i}.png"
                    if p.exists(): self.data.append((ref, p))

        if not self.data:
            raise RuntimeError("no positive pairs built (check pair_kinds and files)")

    def _crop_patch(self, img_path: Path, idx: int) -> Image.Image:
        img = Image.open(img_path).convert('L').convert('RGB')
        top = idx * self.PATCH_SZ
        if top + self.PATCH_SZ > img.height:
            top = max(0, img.height - self.PATCH_SZ)
        return img.crop((0, top, self.PATCH_SZ, top + self.PATCH_SZ))

    def __len__(self): return len(self.data)

    def __getitem__(self, idx: int):
        ref_path, pos_path = self.data[idx]
        with Image.open(ref_path) as img:
            rows_ref = img.height // self.PATCH_SZ
        patch_idx = random.randint(0, max(0, min(self.MAX_IDX - 1, rows_ref - 1)))

        a = self.tfm(self._crop_patch(ref_path, patch_idx))
        p = self.tfm(self._crop_patch(pos_path, patch_idx))

        # 负样本：同 split 的其它序列
        for _ in range(50):
            candidates = [d for d in self.seq_dirs if d != ref_path.parent]
            if not candidates: break
            neg_seq = random.choice(candidates)
            neg_imgs = [x for x in neg_seq.glob('*.png') if x.name != 'ref.png']
            if not neg_imgs: continue
            neg_path = random.choice(neg_imgs)
            try:
                with Image.open(neg_path) as nimg:
                    rows_neg = nimg.height // self.PATCH_SZ
                neg_idx = random.randint(0, max(0, min(self.MAX_IDX - 1, rows_neg - 1)))
                n = self.tfm(self._crop_patch(neg_path, neg_idx))
                break
            except Exception:
                continue
        else:
            n = self.tfm(Image.new('RGB', (self.PATCH_SZ, self.PATCH_SZ), (0, 0, 0)))

        return a, p, n
