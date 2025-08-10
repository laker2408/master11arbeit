from __future__ import annotations
import sys
sys.path.append("/home/chen/projects/master")  


import argparse
import sys
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn as nn
from models.descriptor_model import MultiDescriptor
# ‑‑‑‑‑ Metric helpers ‑‑‑‑‑-from models.descriptor_model import MultiDescriptor----------
def euclidean_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Dense Euclidean distance matrix between two descriptor sets.

    Parameters
    ----------
    a : (D, N)
    b : (D, M)

    Returns
    -------
    dist : (N, M)  Euclidean distances ‖a_i − b_j‖₂
    """
    # (1, N, 1) broadcasting –> (D, N, M) –> (N, M)
    return np.linalg.norm(a[:, :, None] - b[:, None, :], axis=0)


def ratio_test(dist_mat: np.ndarray, ratio_thresh: float = 0.8):
    """
    Lowe ratio test (1st / 2nd nearest) on a distance matrix.

    Returns
    -------
    good : boolean mask of shape (N,)
    nn   : int array of shape (N,) – index of nearest neighbour in b
    """
    nn = dist_mat.argmin(1)
    sorted_d = np.sort(dist_mat, axis=1)
    good = (sorted_d[:, 0] / np.clip(sorted_d[:, 1], 1e-12, None)) < ratio_thresh
    return good, nn


def compute_matching_score(fr1: np.ndarray,
                           fr2: np.ndarray,
                           d1: np.ndarray,
                           d2: np.ndarray,
                           H_gt: np.ndarray,
                           thr: float = 3.0):
    """
    Port of the original MATLAB compute_matching_score in pure NumPy.

    Parameters
    ----------
    fr1, fr2 : (4, N)/(4, M)  keypoint frames [x; y; scale; angle]
    d1, d2   : (D, N)/(D, M)  descriptors (column‑major like VLFeat)
    H_gt     : (3, 3)         ground‑truth homography (img1 → img2)
    thr      : float          reprojection error threshold in px

    Returns
    -------
    score        : float   percentage of correct matches
    correct_num  : int
    total_good   : int
    """
    dist = euclidean_dist(d1, d2)
    good, nn = ratio_test(dist, 0.8)
    idx      = np.where(good)[0]
    total    = len(idx)
    if total == 0:
        return 0.0, 0, 0

    # Homography reprojection
    pts1_h = np.vstack([fr1[:2, idx], np.ones(total)])      # 3×N
    proj_h = H_gt @ pts1_h                                  # 3×N
    proj   = proj_h[:2] / proj_h[2]                         # 2×N
    pts2   = fr2[:2, nn[idx]]                               # 2×N
    err    = np.linalg.norm(proj - pts2, axis=0)
    correct = int(np.sum(err < thr))
    return correct / total * 100.0, correct, total


# ‑‑‑‑‑ Baseline SIFT extractor (OpenCV) ‑‑‑‑‑-------------------------------
sift = cv2.SIFT_create(nfeatures=2000)


def extract_sift(img: np.ndarray):
    """
    Parameters
    ----------
    img : H×W uint8  (grayscale)

    Returns
    -------
    frames : (4, N)  [x; y; scale; angle]
    desc   : (128, N)
    """
    kps, desc = sift.detectAndCompute(img, None)
    if desc is None:          # no keypoints
        return np.empty((4, 0), np.float32), np.empty((128, 0), np.float32)
    pts = np.array([kp.pt for kp in kps], dtype=np.float32)     # (N,2)
    scl = np.array([kp.size   for kp in kps], dtype=np.float32)[None]
    ang = np.array([kp.angle  for kp in kps], dtype=np.float32)[None]
    frames = np.vstack([pts.T, scl, ang])                       # 4×N
    return frames, desc.T.astype(np.float32)                    # 128×N


# ‑‑‑‑‑ SteererNet wrapper ‑‑‑‑‑--------------------------------------------
class SteererNet(nn.Module):
    """
    Thin wrapper that instantiates *your* MultiDescriptor backbone, loads the
    checkpoint, and returns **2‑D descriptor** vectors.

    Notes
    -----
    * Adjust the import line below (“EDIT HERE”) to match your project!
    * Assumes training used 512 dummy points.  Change `num_points` if needed.
    """
    def __init__(self,
                 ckpt_path: str,
                 out_dim: int = 256,
                 use_steerer: bool = True,
                 steerer_type: str = "continuous",
                 num_points: int = 512):
        super().__init__()
        # ---------- EDIT HERE (import path to MultiDescriptor) --------------
      # ← adjust if needed
        # -------------------------------------------------------------------
        self.num_points = num_points
        self.core = MultiDescriptor(out_dim,
                                    use_steerer=use_steerer,
                                    steerer_type=steerer_type)
        # Strip "module." if trained with DataParallel
        state = torch.load(ckpt_path, map_location="cpu")
        if "state_dict" in state:    # lightning / custom
            state = state["state_dict"]
        state = {k.replace("module.", ""): v for k, v in state.items()}
        self.core.load_state_dict(state, strict=False)
        self.core.eval()

    @torch.no_grad()
    def forward(self, patch_1ch: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        patch_1ch : (N,1,H,W) float32  in [0,1]

        Returns
        -------
        desc : (D,N) float32   2‑D descriptor *column‑major*
        """
        x = (patch_1ch - 0.5) / 0.5           # normalize to (−1,1)
        x = x.repeat(1, 3, 1, 1)              # → 3‑channel
        pc = torch.zeros(x.size(0), self.num_points, 3,
                         device=x.device, dtype=x.dtype)
        out = self.core(x, pc, only_branch='2d')

        desc = out["2d"]                      # (N,D)
        return desc.t().contiguous()          # (D,N)


def get_mynet(img_gray: np.ndarray,
              kps_xy: np.ndarray,
              net: SteererNet,
              patch_size: int = 64) -> np.ndarray:
    """
    Extract SteererNet descriptors at given keypoint locations.

    Returns
    -------
    desc : (D, N) float32     (may be empty if no usable patches)
    """
    H, W = img_gray.shape[:2]
    half = patch_size // 2
    patches, keep_idx = [], []

    for i, (x, y) in enumerate(kps_xy):
        if x < half or y < half or x >= W - half or y >= H - half:
            continue
        patch = cv2.getRectSubPix(img_gray, (patch_size, patch_size), (float(x), float(y)))
        patch = torch.from_numpy(patch.astype(np.float32) / 255.0)[None, None]
        patches.append(patch)
        keep_idx.append(i)

    if not patches:
        return np.empty((net.core.out_dim, 0), np.float32)

    patches = torch.cat(patches).to(next(net.parameters()).device)
    desc = net(patches).cpu().numpy()        # (D, n_kept)
    return desc


# ‑‑‑‑‑ Main CLI program ‑‑‑‑‑----------------------------------------------
def main(args):
    img1 = cv2.imread(str(args.img1), cv2.IMREAD_GRAYSCALE)
    img2 = cv2.imread(str(args.img2), cv2.IMREAD_GRAYSCALE)
    if img1 is None or img2 is None:
        sys.exit("Could not read input images.")

    # ----- ground‑truth homography -----
    H_gt = np.loadtxt(args.homography, dtype=np.float32).reshape(3, 3)

    # ----- SIFT baseline -----
    fr1_s, d1_s = extract_sift(img1)
    fr2_s, d2_s = extract_sift(img2)
    sift_score, sift_correct, sift_total = compute_matching_score(
        fr1_s, fr2_s, d1_s, d2_s, H_gt, args.thr)

    # ----- MyNet 2‑D descriptor -----
    kps1_xy  = fr1_s[:2].T                       # (N,2) – reuse SIFT keypoints
    kps2_xy  = fr2_s[:2].T
    steerer  = SteererNet(args.ckpt, out_dim=args.out_dim,
                          use_steerer=not args.no_steerer,
                          steerer_type=args.steerer_type).cuda()
    d1_m = get_mynet(img1, kps1_xy, steerer, patch_size=args.patch)
    d2_m = get_mynet(img2, kps2_xy, steerer, patch_size=args.patch)
    print("MyNet desc1 shape:", d1_m.shape, "mean:", np.mean(d1_m), "std:", np.std(d1_m))
    print("MyNet desc2 shape:", d2_m.shape, "mean:", np.mean(d2_m), "std:", np.std(d2_m))

    my_score, my_correct, my_total = compute_matching_score(
        fr1_s, fr2_s, d1_m, d2_m, H_gt, args.thr)

    # ----- Report -----
    print(f"=== Matching‑score evaluation (thr={args.thr}px) ===")
    print(f" MyNet  : {my_score:6.2f}%  "
          f"(correct {my_correct}/{my_total} good matches)")
    print(f" SIFT   : {sift_score:6.2f}%  "
          f"(correct {sift_correct}/{sift_total} good matches)")
    print("Note: both descriptors are evaluated on *identical* SIFT keypoints.")


# ‑‑‑‑‑ Argument parser ‑‑‑‑‑----------------------------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Evaluate SteererNet 2‑D descriptor vs. SIFT "
                    "with geometry‑verified matching score.")
    p.add_argument("--img1", required=True, type=Path,
                   help="Path to first image (grayscale or colour).")
    p.add_argument("--img2", required=True, type=Path,
                   help="Path to second image.")
    p.add_argument("--homography", required=True, type=Path,
                   help="TXT file containing the 3×3 ground‑truth homography "
                        "mapping img1 → img2.")
    p.add_argument("--ckpt", required=True, type=Path,
                   help="Checkpoint (.pth) for SteererNet.")
    p.add_argument("--out_dim", default=256, type=int,
                   help="Descriptor dimensionality used in training "
                        "(default 256).")
    p.add_argument("--patch", default=64, type=int,
                   help="Square patch size extracted around each keypoint "
                        "(default 64).")
    p.add_argument("--thr", default=3.0, type=float,
                   help="Reprojection‑error threshold in pixels (default 3).")
    p.add_argument("--no_steerer", action="store_true",
                   help="Disable steerable descriptor branch "
                        "(for ablative testing).")
    p.add_argument("--steerer_type", default="continuous",
                   choices=["continuous", "discrete"],
                   help="Steerer type used during training (default continuous)")
    main(p.parse_args())
