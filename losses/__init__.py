# losses/__init__.py
from .triplet_loss import TripletLoss
from .focal_triplet import FocalTriplet
from .focal_triplet import FocalTriplet, BatchFocalTriplet

__all__ = ["TripletLoss", "FocalTriplet"]
