# /home/chen/projects/master/datasets/__init__.py
from .triplet_dataset import TripletDS
from .newpatch_dataset import NewPatchDataset
from .hpatches_dataset import HPatchesTripletFromSplit

__all__ = [
    "TripletDS",
    "NewPatchDataset",
    "HPatchesTripletFromSplit",
]
