# datasets/gazebo.py
import os, random
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class GazeboBeforeAfterPairs(Dataset):
    """
    目录结构：
      root/obj/{Easy,Medium,Hard}/feature_x/
        patch_before_*.png
        patch_after_*.png
        *_depth.png  # 忽略
    返回：(before, after)；负样本由 batch 内其他样本自然提供（HardNet 风格）
    """
    def __init__(self, root, difficulties=("Easy","Medium","Hard"),
                 image_size=32, mean=0.443728476019, std=0.20197947209,
                 augment=True):
        super().__init__()
        self.pairs = []  # [(before_path, after_path)]
        diffs = set(difficulties)

        for obj in sorted(os.listdir(root)):
            obj_dir = os.path.join(root, obj)
            if not os.path.isdir(obj_dir): continue
            for d in os.listdir(obj_dir):
                if d not in diffs: continue
                d_dir = os.path.join(obj_dir, d)
                if not os.path.isdir(d_dir): continue
                for feat in os.listdir(d_dir):
                    fdir = os.path.join(d_dir, feat)
                    if not os.path.isdir(fdir): continue
                    files = [f for f in os.listdir(fdir) if f.endswith(".png") and not f.endswith("_depth.png")]
                    befores = [os.path.join(fdir, f) for f in files if f.startswith("patch_before")]
                    afters  = [os.path.join(fdir, f) for f in files if f.startswith("patch_after")]
                    if not befores or not afters: 
                        continue
                    before = befores[0]
                    for a in afters:    # 展开 3 个 after
                        self.pairs.append((before, a))

        if not self.pairs:
            raise RuntimeError(f"No (before, after) pairs found under {root}")

        base = [
            transforms.Grayscale(1),
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize((mean,), (std,))
        ]
        aug = [
            transforms.RandomRotation(5, Image.BILINEAR),
            transforms.RandomResizedCrop(image_size, scale=(0.9,1.0), ratio=(0.9,1.1)),
            transforms.RandomHorizontalFlip(p=0.5),
        ]
        self.tf = transforms.Compose((aug if augment else []) + base)

    def __len__(self): return len(self.pairs)

    def __getitem__(self, idx):
        pa, pb = self.pairs[idx]
        a = self.tf(Image.open(pa))
        p = self.tf(Image.open(pb))
        return a, p
