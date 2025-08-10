import random
import json
from pathlib import Path
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from utils.depth_utils import depth2pc


class NewPatchDataset(Dataset):
    def __init__(self, root, N=512, tfm=None):
        self.root = Path(root)
        self.N, self.tfm = N, tfm
        self.items = []

        self.K_dict = {}
        for obj in self.root.iterdir():
            if not obj.is_dir():
                continue
            meta = obj / 'metadata.json'
            if meta.exists():
                with open(meta) as f:
                    intr = json.load(f).get("camera_intrinsics", {})
                fx = intr.get("fx", 1.0)
                fy = intr.get("fy", 1.0)
                cx = intr.get("cx", 0.5)
                cy = intr.get("cy", 0.5)
                K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float32)
            else:
                K = np.eye(3, dtype=np.float32)
            self.K_dict[str(obj)] = K

        for feat in self.root.glob('**/feature_*'):
            b_imgs = [f for f in feat.iterdir() if f.name.startswith('patch_before') and f.suffix == '.png' and '_depth' not in f.name]
            a_imgs = [f for f in feat.iterdir() if f.name.startswith('patch_after') and f.suffix == '.png' and '_depth' not in f.name]
            if b_imgs and a_imgs:
                self.items.append((feat, b_imgs[0].name, a_imgs[0].name))

        self.before_dict = {
            str(f): [p for p in f.iterdir() if p.name.startswith('patch_before') and p.suffix == '.png' and '_depth' not in p.name]
            for f in self.root.glob('**/feature_*')
        }

    def __len__(self):
        return len(self.items)

    def _load(self, folder: Path, img_name: str):
        img = Image.open(folder / img_name).convert('RGB')
        dep_path = folder / img_name.replace('.png', '_depth.png')
        dep, has_depth = None, False
        if dep_path.exists():
            dep = np.array(Image.open(dep_path)).astype(np.float32) / 1000.0
            has_depth = True
# ✅ 强制 Resize 成 64×64
        if self.tfm:
            img = self.tfm(img)
        else:
            img = transforms.Compose([
                transforms.Resize((64, 64)),
                transforms.ToTensor()
            ])(img)

        obj_folder = str(folder.parent.parent)
        K = self.K_dict.get(obj_folder, np.eye(3))
        pts = depth2pc(dep, K, self.N) if dep is not None else torch.zeros(self.N, 3)
        return img, pts, has_depth

    def __getitem__(self, idx):
        folder, b_name, a_name = self.items[idx]
        a_i, a_p, a_has = self._load(folder, b_name)
        p_i, p_p, p_has = self._load(folder, a_name)

        candidates = [f for f, imgs in self.before_dict.items() if f != str(folder) and len(imgs) > 0]
        if not candidates:
            raise RuntimeError(f"No valid negative folders for index {idx}")
        
        neg_folder = random.choice(candidates)
        neg_img = random.choice(self.before_dict[neg_folder])

        n_i, n_p, n_has = self._load(Path(neg_folder), neg_img.name)
        return a_i, p_i, n_i, a_p, p_p, n_p, a_has, p_has, n_has
