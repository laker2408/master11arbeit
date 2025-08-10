import random
from pathlib import Path
from typing import List, Tuple, Optional, Union

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class HPatchesTripletDS(Dataset):
    """
    HPatches→(anchor, positive, negative) 三元组数据集。

    兼容旧调用：
        HPatchesTripletDS(root, tfm)              # 用所有序列
    新功能：
        split='train' / 'test'                   # 划分训练/测试
        train_sequences=80                      # 训练集前N序列
        max_idx=80                              # 每张图最多 patch 行
    """
    PATCH_SZ = 65
    _DEFAULT_MAX_IDX = 50

    def __init__(self,
                 root: Union[str, Path],
                 tfm=None,
                 *,
                 split: Optional[str] = None,
                 train_sequences: int = 80,
                 max_idx: Optional[int] = None):
        super().__init__()

        self.root = Path(root)
        self.tfm = tfm if tfm else transforms.ToTensor()
        self.MAX_IDX = max_idx if max_idx is not None else self._DEFAULT_MAX_IDX

        all_seq_dirs: List[Path] = sorted(
            [d for d in self.root.glob('*') if d.name.startswith('i_')]
)

        if not all_seq_dirs:
            raise RuntimeError(f'目录 {self.root} 为空或不存在')

        if split is None:
            self.seq_dirs = all_seq_dirs
        else:
            split = split.lower()
            if split == 'train':
                self.seq_dirs = all_seq_dirs[:train_sequences]
            elif split == 'test':
                self.seq_dirs = all_seq_dirs[train_sequences:]
            else:
                raise ValueError("split 只能是 'train'、'test' 或 None")

        if len(self.seq_dirs) == 0:
            raise RuntimeError(f'{split} split 为空，请检查 train_sequences 和目录数量')

        self.data: List[Tuple[Path, Path]] = []
        for seq in self.seq_dirs:
            ref = seq / 'ref.png'
            if not ref.exists():
                continue
            for i in range(1, 6):
                e = seq / f'e{i}.png'
                h = seq / f'h{i}.png'
                if e.exists():
                    self.data.append((ref, e))
                if h.exists():
                    self.data.append((ref, h))

        if not self.data:
            raise RuntimeError('数据为空，请检查 HPatches 目录结构')

    def _crop_patch(self, img_path: Path, idx: int) -> Image.Image:
        img = Image.open(img_path).convert('L').convert('RGB')
        top = idx * self.PATCH_SZ
        if top + self.PATCH_SZ > img.height:
            top = max(0, img.height - self.PATCH_SZ)
        return img.crop((0, top, self.PATCH_SZ, top + self.PATCH_SZ))

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        ref_path, pos_path = self.data[idx]

        with Image.open(ref_path) as img:
            rows_ref = img.height // self.PATCH_SZ
        patch_idx = random.randint(0, min(self.MAX_IDX - 1, rows_ref - 1))

        a = self.tfm(self._crop_patch(ref_path, patch_idx))
        p = self.tfm(self._crop_patch(pos_path, patch_idx))

        for _ in range(50):
            neg_seq = random.choice([d for d in self.seq_dirs if d != ref_path.parent])
            neg_imgs = list(neg_seq.glob('*.png'))
            if not neg_imgs:
                continue
            neg_path = random.choice(neg_imgs)
            try:
                with Image.open(neg_path) as nimg:
                    rows_neg = nimg.height // self.PATCH_SZ
                neg_idx = random.randint(0, min(self.MAX_IDX - 1, rows_neg - 1))
                n = self.tfm(self._crop_patch(neg_path, neg_idx))
                break
            except Exception:
                continue
        else:
            n = self.tfm(Image.new('RGB', (self.PATCH_SZ, self.PATCH_SZ),
                                   tuple(random.randint(0, 255) for _ in range(3))))

        return a, p, n
