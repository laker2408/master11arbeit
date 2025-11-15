# __init__.py
from .blocks2d import HardNet
from .blocks3d_1 import Block3D_1
from .blocks3d_2 import Block3D_2
from .fusers import Fuser, FuserBank
from .concat import Concatenator, ConcatenatorBank

from .descriptor_onemodel import MultiDescriptor  # 若仍保留原总装
from .pointnet_encoder import PointNetPPEncoder
from .image3d_encoder import Image3DEncoderViT
from .steerer import (
    DiscreteSteerer, ContinuousSteerer,
    AttentionSteerer1, AttentionSteerer2, AttentionSteerer3
)
