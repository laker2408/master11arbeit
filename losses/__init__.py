# losses/__init__.py
from .triplet_loss import TripletLoss
from .focal_triplet import FocalTriplet

__all__ = ["TripletLoss", "FocalTriplet"]
