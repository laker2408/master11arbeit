import numpy as np
import torch
try:
    import OpenEXR, Imath
except ImportError:
    OpenEXR, Imath = None, None

def load_exr(path, ch="Depth"):
    if OpenEXR is None:
        raise RuntimeError("OpenEXR not installed")
    exr = OpenEXR.InputFile(str(path))
    dw = exr.header()['dataWindow']
    H, W = dw.max.y - dw.min.y + 1, dw.max.x - dw.min.x + 1
    raw = exr.channel(ch, Imath.PixelType(Imath.PixelType.FLOAT))
    return np.frombuffer(raw, np.float32).reshape(H, W)

def depth2pc(depth, K, N=512, radius=0.05):
    H, W = depth.shape
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    xs, ys = np.meshgrid(np.arange(W), np.arange(H))
    Z = depth
    m = (Z > 0.1) & (Z < 5.0)
    X = (xs - cx) * Z / fx
    Y = (ys - cy) * Z / fy
    pts = np.stack([X, Y, Z], -1)[m]
    if pts.size == 0:
        return torch.zeros(N, 3)
    pts -= pts.mean(0, keepdims=True)
    C = pts.T @ pts / pts.shape[0]
    U = np.linalg.eigh(C)[1][:, ::-1]
    U *= np.sign(U[0])
    pts = pts @ U
    d = np.linalg.norm(pts, 2, 1)
    pts = pts[d < radius] if (d < radius).any() else pts
    idx = np.random.choice(len(pts), N, replace=len(pts) < N)
    return torch.from_numpy(pts[idx]).float()

def load_K(txt):
    fx, fy, cx, cy = map(float, open(txt).read().split()[1::2])
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float32)
