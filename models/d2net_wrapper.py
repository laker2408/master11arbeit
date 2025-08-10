import torch, pathlib
from types import SimpleNamespace
from importlib import import_module

class D2Net(torch.nn.Module):
    def __init__(self,
                 model_file='d2_tf',        # 'd2_tf' or 'd2_tf_no_relu'
                 weight_path='weights/d2_tf.pth',
                 use_relu=True,
                 use_cuda=True):
        """
        Wrapper 兼容原官方 forward：
            keypoints, scores, descriptors = model(img, output_size=(w,h))
        """
        super().__init__()
        self.device = torch.device('cuda' if use_cuda and torch.cuda.is_available() else 'cpu')

        # --- 1) 动态导入官方网络定义 ---
        # 官方 repo: github.com/mihaidusmanu/d2-net
        d2_module = import_module('d2net.models')
        self.net = d2_module.D2NetModel(relu=use_relu).to(self.device).eval()

        # --- 2) 加载预训练权重 (.pth / .tar 都行) ---
        weight_path = pathlib.Path(weight_path).expanduser()
        if not weight_path.is_file():
            raise FileNotFoundError(f'D2-Net weight not found: {weight_path}')
        state = torch.load(weight_path, map_location=self.device)
        if 'state_dict' in state:
            state = state['state_dict']
        self.net.load_state_dict(state, strict=True)

        # --- 3) 一些默认超参 ---
        self.conf = SimpleNamespace(max_edge=1600, max_sum_edges=2800)

    @torch.no_grad()
    def forward(self, image_tensor, output_size=None):
        """
        Args:
            image_tensor: 1×3×H×W, RGB, 0–1 float32
            output_size:  (W,H) 原图大小
        Returns:
            keypoints:  N×2 (x,y)
            scores:     N
            descriptors:N×512
        """
        from d2net.models import generate_dense_features, non_maximum_suppression, \
                                 extract_keypoints, compute_descriptors

        # 1) dense feature map & scores
        fmap, scores = generate_dense_features(self.net, image_tensor)
        # 2) NMS → keypoints (x,y), 随带 scores
        kps, sc = extract_keypoints(scores, max_edge=self.conf.max_edge,
                                    max_sum_edges=self.conf.max_sum_edges)
        # 3) 描述子
        desc = compute_descriptors(kps, fmap)

        return kps, sc, desc
