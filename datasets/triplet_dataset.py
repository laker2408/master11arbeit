import os, random
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from utils.depth_utils import load_exr, depth2pc, load_K


class TripletDS(Dataset):
    def __init__(self, root, N=512, tfm=None, intra_obj_neg=False):
        self.root = Path(root)
        self.N = N
        self.tfm = tfm
        self.intra = intra_obj_neg
        self.K = {}
        self.items = []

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
        img = Image.open(self.root / obj / 'patch/png' / pt / name).convert('RGB')
        dep_path = self.root / obj / 'patch/exr' / pt / name.replace('.png', '.exr')
        dep = load_exr(dep_path, 'Z') if dep_path.exists() else None
# ✅ 强制 Resize 成 64×64
        if self.tfm:
            img = self.tfm(img)
        else:
            img = transforms.Compose([
                transforms.Resize((64, 64)),
                transforms.ToTensor()
            ])(img)

        pts = depth2pc(dep, self.K[obj], self.N) if dep is not None else torch.zeros(self.N, 3)
        has_depth = dep is not None
        return img, pts, has_depth

    def __getitem__(self, idx):
        obj, pt, a_name, p_name = self.items[idx]
        a_i, a_p, a_has_depth = self._read(obj, pt, a_name)
        p_i, p_p, p_has_depth = self._read(obj, pt, p_name)

        if self.intra:
            neg_obj = obj
            neg_pt = random.choice(list(self.by_obj[obj] - {pt}))
        else:
            neg_obj = random.choice([o for o in self.obj_names if o != obj])
            neg_pt = random.choice(list(self.by_obj[neg_obj]))

        neg_name = random.choice(os.listdir(self.root / neg_obj / 'patch/png' / neg_pt))
        n_i, n_p, n_has_depth = self._read(neg_obj, neg_pt, neg_name)

        return a_i, p_i, n_i, a_p, p_p, n_p, a_has_depth, p_has_depth, n_has_depth
