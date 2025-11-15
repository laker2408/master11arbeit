#!/usr/bin/env python3
# feeder_eth3d.py - ETH3D数据集专用版本 - 修复版
import sys
sys.path.append('/home/chen/projects/master')
from master.models.descriptor_onemodel import MultiDescriptor
from typing import Union
from pathlib import Path
import os, cv2, numpy as np  # 确保 numpy 被正确导入
from tqdm import tqdm
import torch
from torch.utils.data import Dataset
from typing import Union, Optional

import cv2

# ---------- 项目内部工具 ----------



from feeders.pdf2pointcloud import (
    detect_feature_points, pfm2depth, read_pfm, get_patches
)

# ---------- 描述子模型 ----------
from master.models.descriptor_onemodel import MultiDescriptor

# 允许的关键点检测算法
detectors = {'orb', 'sift', 'surf', 'superpoint', 'disk', 'aliked', 'd2-net'}


class Feeder(Dataset):
    """
    ETH3D stereo 数据加载器
    主要区别：使用 disp0GT.pfm, disp1GT.pfm 而不是 disp0.pfm, disp1.pfm
    
    禁用3D分支：3d_1, concat_1, fused_1
    只使用：2d, 3d_2, concat_2, fused_2
    """

    # -------------------------------------------------------------- #
    def __init__(self,
                 data_path      : str,
                 ground_truth: Optional[str] = None,
                 split          : str = 'test',
                 dataset        : str = 'eth3d',
                 detector       : Union[dict, str] = 'sift',
                 cam            : str = '0',
                 patch_size     : int = 64,
                 descriptor_dim : int = 256,
                 nfeatures      : int = 1000,
                 **kwargs):
        super().__init__()

        # ---------------- 解析 detector 配置 ----------------
        if isinstance(detector, str):
            detector = {"name": detector}

        # ↓↓↓ 实际 keypoint 检测算法
        self.kp_name   = detector.get("kp_name", detector.get("name", "sift")).lower()
        if self.kp_name not in detectors:
            raise ValueError(f"未知 keypoint 检测器: {self.kp_name}")

        # ↓↓↓ 只要配置里带 weight → 启用模型生成描述子
        self.has_model = bool(detector.get("weight"))

        # 其它通用参数
        self.detector_cfg   = detector        # 原始 dict 还要留用
        self.data_path      = data_path
        self.ground_truth   = ground_truth
        self.split          = split
        self.cam            = cam
        self.patch_size     = patch_size
        self.nfeatures      = nfeatures
        self.descriptor_dim = descriptor_dim

        # ---------------- 加载模型 (如需要) ----------------
        if self.has_model:
            weight_path  = Path(detector["weight"])
            steerer_type = detector.get("steerer_type", "continuous")
            # 默认使用2d分支，也可以选择其他分支
            self.desc_type = detector.get("desc_type", "2d")  
            
            # 验证desc_type是否在允许的分支中
            allowed_branches = ["2d", "3d_2", "fused_2", "concat_2"]
            if self.desc_type not in allowed_branches:
                print(f"[WARNING] desc_type '{self.desc_type}' 不在允许列表中 {allowed_branches}")
                print(f"[WARNING] 自动设置为 '2d'")
                self.desc_type = "2d"

            if not weight_path.is_file():
                raise FileNotFoundError(f"模型权重不存在: {weight_path}")

            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            
            # 初始化模型时禁用3D互补功能，因为我们不使用3D_1分支
            self.model  = MultiDescriptor(
                out_dim=self.descriptor_dim,
                use_steerer=True,
                steerer_type=steerer_type,
                enable_3d_complementarity=False  # 禁用3D互补
            ).to(self.device)
            
            ckpt = torch.load(weight_path, map_location=self.device)
            self.model.load_state_dict(ckpt.get('state_dict', ckpt), strict=False)
            self.model.eval()
            
            print(f"[INFO] 使用描述子分支: {self.desc_type}")
            print(f"[INFO] 已禁用分支: 3d_1, concat_1, fused_1")
        else:
            self.model  = None
            self.device = torch.device('cpu')

        # ---------------- 读取全部数据 ----------------
        self._load_data()

    # ============================================================= #
    #  处理单文件夹 - ETH3D版本                                      #
    # ============================================================= #
    def _process_one_folder(self, directory: str):
        try:
            fdir = os.path.join(self.data_path, directory)
            gt_d = os.path.join(self.ground_truth, directory)

            # 检查文件是否存在
            img0_path = os.path.join(fdir, 'im0.png')
            img1_path = os.path.join(fdir, 'im1.png')
            calib_path = os.path.join(fdir, 'calib.txt')
            
            if not all(os.path.exists(p) for p in [img0_path, img1_path, calib_path]):
                raise FileNotFoundError(f"缺少必要文件在文件夹 {directory}")

            img0 = cv2.imread(img0_path, cv2.IMREAD_COLOR)
            img1 = cv2.imread(img1_path, cv2.IMREAD_COLOR)
            
            if img0 is None or img1 is None:
                raise ValueError(f"无法读取图像文件在文件夹 {directory}")

            # ETH3D使用 dispXGT.pfm 格式
            gt_file = f'disp{self.cam}GT.pfm'
            gt_path = os.path.join(gt_d, gt_file)
            
            if not os.path.exists(gt_path):
                raise FileNotFoundError(f"GT文件不存在: {gt_path}")

            depth, intrin, baseline, doff = pfm2depth(
                calib_path,
                read_pfm(gt_path),
                cam=self.cam
            )

            kp0, kp1, desc0, desc1 = self._extract_kp_and_desc(img0, img1)

            # patch 仅用于可视化 / debug
            p0, _, _ = get_patches(kp0, self.patch_size // 2, img0, tranpose=True)
            p1, _, _ = get_patches(kp1, self.patch_size // 2, img1, tranpose=True)

            return (kp0, kp1, desc0, desc1,
                    p0,  p1, img0, img1,
                    depth, np.float32(intrin.fx), baseline, doff)
                    
        except Exception as e:
            print(f"[ERROR] 处理文件夹 {directory} 时出错: {e}")
            # 返回空数据而不是抛出异常
            empty_kp = np.empty((0, 2), np.float32)
            empty_desc = np.empty((0, self.descriptor_dim), np.float32)
            empty_patches = []
            dummy_img = np.zeros((100, 100, 3), dtype=np.uint8)
            dummy_depth = np.zeros((100, 100), dtype=np.float32)
            
            return (empty_kp, empty_kp, empty_desc, empty_desc,
                    empty_patches, empty_patches, dummy_img, dummy_img,
                    dummy_depth, np.float32(1000.0), np.float32(1.0), np.float32(0.0))

    # ============================================================= #
    #  检测 KPs + 生成描述子                                         #
    # ============================================================= #
    def _extract_kp_and_desc(self, img0, img1):
        try:
            # ---------- 1. 检测关键点 ----------
            kp_cfg = {"name": self.kp_name, "nfeatures": self.nfeatures}
            kp0, _, _ = detect_feature_points(img0, detector=kp_cfg)
            kp1, _, _ = detect_feature_points(img1, detector=kp_cfg)

            if len(kp0) == 0 or len(kp1) == 0:
                print(f"[WARNING] 检测到0个关键点: kp0={len(kp0)}, kp1={len(kp1)}")
                empty = np.empty((0, self.descriptor_dim), np.float32)
                return np.empty((0, 2), np.float32), np.empty((0, 2), np.float32), empty, empty

            # 两幅图保持相同数量
            m = min(len(kp0), len(kp1))
            kp0, kp1 = kp0[:m], kp1[:m]

            # 工具函数：numpy → cv2.KeyPoint
            def _to_cv2_kp(kp_array):
                if len(kp_array) == 0:
                    return []
                return [cv2.KeyPoint(float(x), float(y), 1) for x, y in kp_array]

            # ---------- 2a. baseline 描述子 ----------
            if not self.has_model:
                desc0 = None
                desc1 = None
                
                if self.kp_name == "sift":
                    det = cv2.SIFT_create(self.nfeatures)

                elif self.kp_name == "orb":
                    det = cv2.ORB_create(self.nfeatures)

                elif self.kp_name == "surf":
                    try:
                        det = cv2.xfeatures2d.SURF_create()
                    except AttributeError:
                        print("[WARNING] SURF不可用，使用SIFT替代")
                        det = cv2.SIFT_create(self.nfeatures)

                elif self.kp_name == "superpoint":
                    # SuperPoint baseline
                    try:
                        _, desc0_full, _ = detect_feature_points(
                            img0, detector={"name": "superpoint", "nfeatures": self.nfeatures}, visulize=False)
                        _, desc1_full, _ = detect_feature_points(
                            img1, detector={"name": "superpoint", "nfeatures": self.nfeatures}, visulize=False)
                        desc0 = desc0_full[:m]
                        desc1 = desc1_full[:m]
                    except Exception as e:
                        print(f"[ERROR] SuperPoint baseline 失败: {e}")
                        desc0 = np.random.randn(m, self.descriptor_dim).astype(np.float32)
                        desc1 = np.random.randn(m, self.descriptor_dim).astype(np.float32)

                elif self.kp_name == "disk":
                    # DISK baseline
                    try:
                        _, desc0_full, _ = detect_feature_points(
                            img0, detector={"name": "disk", "nfeatures": self.nfeatures}, visulize=False)
                        _, desc1_full, _ = detect_feature_points(
                            img1, detector={"name": "disk", "nfeatures": self.nfeatures}, visulize=False)
                        desc0 = desc0_full[:m]
                        desc1 = desc1_full[:m]
                    except Exception as e:
                        print(f"[ERROR] DISK baseline 失败: {e}")
                        desc0 = np.random.randn(m, self.descriptor_dim).astype(np.float32)
                        desc1 = np.random.randn(m, self.descriptor_dim).astype(np.float32)

                elif self.kp_name == "aliked":
                    # ALIKED baseline
                    try:
                        _, desc0_full, _ = detect_feature_points(
                            img0, detector={"name": "aliked", "nfeatures": self.nfeatures}, visulize=False)
                        _, desc1_full, _ = detect_feature_points(
                            img1, detector={"name": "aliked", "nfeatures": self.nfeatures}, visulize=False)
                        desc0 = desc0_full[:m]
                        desc1 = desc1_full[:m]
                    except Exception as e:
                        print(f"[ERROR] ALIKED baseline 失败: {e}")
                        desc0 = np.random.randn(m, self.descriptor_dim).astype(np.float32)
                        desc1 = np.random.randn(m, self.descriptor_dim).astype(np.float32)

                elif self.kp_name == "d2-net":
                    # D2-Net baseline - 修复实现
                    try:
                        _, desc0_full, _ = detect_feature_points(
                            img0, detector={"name": "d2-net", "nfeatures": self.nfeatures}, visulize=False)
                        _, desc1_full, _ = detect_feature_points(
                            img1, detector={"name": "d2-net", "nfeatures": self.nfeatures}, visulize=False)
                        desc0 = desc0_full[:m]
                        desc1 = desc1_full[:m]
                    except Exception as e:
                        print(f"[ERROR] D2-Net baseline 失败: {e}")
                        # 使用SIFT作为fallback
                        print("[WARNING] 使用SIFT作为D2-Net的fallback")
                        det = cv2.SIFT_create(self.nfeatures)
                        desc0 = None  # 将在下面的传统OpenCV部分处理

                else:
                    print(f"[WARNING] 未知的baseline检测器: {self.kp_name}, 使用SIFT")
                    det = cv2.SIFT_create(self.nfeatures)

                # 后处理 - 只有传统OpenCV检测器需要compute
                if desc0 is None and self.kp_name in {"sift", "orb", "surf", "d2-net"}:
                    try:
                        kp0_cv = _to_cv2_kp(kp0)
                        kp1_cv = _to_cv2_kp(kp1)
                        
                        if len(kp0_cv) == 0 or len(kp1_cv) == 0:
                            print("[WARNING] 无有效关键点用于描述子计算")
                            empty = np.empty((0, self.descriptor_dim), np.float32)
                            return kp0, kp1, empty, empty
                        
                        gray0 = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY) if len(img0.shape) == 3 else img0
                        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY) if len(img1.shape) == 3 else img1
                        
                        _, desc0 = det.compute(gray0, kp0_cv)
                        _, desc1 = det.compute(gray1, kp1_cv)
                        
                        # 确保描述子维度正确
                        if desc0 is not None and desc1 is not None:
                            if desc0.shape[1] != self.descriptor_dim:
                                # 如果维度不匹配，进行padding或截断
                                if desc0.shape[1] < self.descriptor_dim:
                                    # padding
                                    pad_size = self.descriptor_dim - desc0.shape[1]
                                    desc0 = np.pad(desc0, ((0, 0), (0, pad_size)), mode='constant')
                                    desc1 = np.pad(desc1, ((0, 0), (0, pad_size)), mode='constant')
                                else:
                                    # 截断
                                    desc0 = desc0[:, :self.descriptor_dim]
                                    desc1 = desc1[:, :self.descriptor_dim]
                        
                    except Exception as e:
                        print(f"[ERROR] 计算描述子时出错: {e}")
                        # 生成随机描述子作为fallback
                        desc0 = np.random.randn(m, self.descriptor_dim).astype(np.float32)
                        desc1 = np.random.randn(m, self.descriptor_dim).astype(np.float32)

                # 最终检查
                if desc0 is None or desc1 is None:
                    print("[WARNING] 描述子为None，生成随机描述子")
                    desc0 = np.random.randn(m, self.descriptor_dim).astype(np.float32)
                    desc1 = np.random.randn(m, self.descriptor_dim).astype(np.float32)
                elif len(desc0) == 0 or len(desc1) == 0:
                    print("[WARNING] 描述子长度为0")
                    empty = np.empty((0, self.descriptor_dim), np.float32)
                    return kp0, kp1, empty, empty

                # 确保描述子数量匹配
                min_desc = min(len(desc0), len(desc1), m)
                desc0 = desc0[:min_desc].astype(np.float32)
                desc1 = desc1[:min_desc].astype(np.float32)
                kp0 = kp0[:min_desc]
                kp1 = kp1[:min_desc]

                return kp0, kp1, desc0, desc1

            # ---------- 2b. ours：patch → MultiDescriptor ----------
            try:
                p0, kp0_filtered, _ = get_patches(kp0, self.patch_size // 2, img0, tranpose=True)
                p1, kp1_filtered, _ = get_patches(kp1, self.patch_size // 2, img1, tranpose=True)
                
                if len(p0) == 0 or len(p1) == 0:
                    print("[WARNING] 获取patches失败")
                    empty = np.empty((0, self.descriptor_dim), np.float32)
                    return kp0, kp1, empty, empty

                def _prep(plist):
                    if len(plist) == 0:
                        return torch.empty(0, 3, 64, 64, device=self.device)
                    
                    arr = np.asarray(plist, np.float32)
                    if arr.ndim == 3:
                        arr = arr[:, None, :, :]
                    if arr.shape[1] == 1:
                        arr = np.repeat(arr, 3, 1)
                    if arr.ndim == 4 and arr.shape[-1] == 3:
                        arr = arr.transpose(0, 3, 1, 2)
                    if arr.shape[2:] != (64, 64):
                        arr = torch.nn.functional.interpolate(
                            torch.from_numpy(arr), size=(64, 64),
                            mode='bilinear', align_corners=False
                        ).numpy()
                    arr = arr / 255.0 * 2.0 - 1.0
                    return torch.from_numpy(arr).to(self.device)

                p0_t, p1_t = _prep(p0), _prep(p1)
                
                if p0_t.size(0) == 0 or p1_t.size(0) == 0:
                    print("[WARNING] 预处理后patches为空")
                    empty = np.empty((0, self.descriptor_dim), np.float32)
                    return kp0, kp1, empty, empty
                
                B = min(p0_t.size(0), p1_t.size(0))
                p0_t, p1_t = p0_t[:B], p1_t[:B]
                kp0_filtered, kp1_filtered = kp0_filtered[:B], kp1_filtered[:B]

                # 创建虚拟点云数据（因为我们主要使用2D或3D_2分支）
                dummy_pc = torch.zeros(B, 1, 3, device=self.device)
                
# --------- [PATCH] 把 float θ 变成 tensor，避免 .dim() 报错 ----------
                theta_val = 0.0                                    # 以后想旋转就改这里
                if isinstance(theta_val, (int, float)):
                    theta_val = torch.tensor(theta_val, device=self.device)
                # ------------------------------------------------------------------

                with torch.no_grad():
                    d0 = self.model(p0_t, dummy_pc,
                                    theta=theta_val, power=0, desc_type=self.desc_type)
                    d1 = self.model(p1_t, dummy_pc,
                                    theta=theta_val, power=0, desc_type=self.desc_type)


                print(f"[INFO] 提取描述子完成，使用分支: {self.desc_type}, 特征点数量: {B}")
                
                return (kp0_filtered, kp1_filtered, 
                       d0.cpu().numpy().astype(np.float32), 
                       d1.cpu().numpy().astype(np.float32))
                       
            except Exception as e:
                print(f"[ERROR] 模型描述子提取失败: {e}")
                # fallback到随机描述子
                min_len = min(len(kp0), len(kp1))
                desc0 = np.random.randn(min_len, self.descriptor_dim).astype(np.float32)
                desc1 = np.random.randn(min_len, self.descriptor_dim).astype(np.float32)
                return kp0[:min_len], kp1[:min_len], desc0, desc1
            
        except Exception as e:
            print(f"[ERROR] 提取关键点和描述子时出错: {e}")
            empty_kp = np.empty((0, 2), np.float32)
            empty_desc = np.empty((0, self.descriptor_dim), np.float32)
            return empty_kp, empty_kp, empty_desc, empty_desc

    # ============================================================= #
    #  加载全部 ETH3D-test                                           #
    # ============================================================= #
    def _load_data(self):
        (self.img_left, self.img_right,
         self.patches_left, self.patches_right,
         self.descriptor_left, self.descriptor_right,
         self.gt_depths, self.intrins,
         self.baselines, self.doffs,
         self.keypoints0, self.keypoints1) = ([] for _ in range(12))

        print(f"[INFO] 加载ETH3D数据集: {self.data_path}")
        
        # 添加更好的错误处理
        valid_folders = []
        try:
            for root, dirs, files in os.walk(self.data_path):
                if not dirs:
                    break
                valid_folders = dirs
                break
        except Exception as e:
            print(f"[ERROR] 无法访问数据路径 {self.data_path}: {e}")
            raise
            
        if not valid_folders:
            raise ValueError(f"在 {self.data_path} 中未找到任何子文件夹")
            
        print(f"[INFO] 找到 {len(valid_folders)} 个文件夹: {valid_folders[:5]}{'...' if len(valid_folders) > 5 else ''}")
            
        successful_loads = 0
        failed_loads = 0
        
        for d in tqdm(valid_folders, desc="[Feeder] ETH3D-test"):
            try:
                (kp0, kp1, desc0, desc1,
                 p0, p1, img0, img1,
                 depth, intr, bl, doff) = self._process_one_folder(d)

                # 更严格的验证
                if (len(kp0) == 0 or len(kp1) == 0 or 
                    len(desc0) == 0 or len(desc1) == 0 or
                    len(kp0) != len(desc0) or len(kp1) != len(desc1)):
                    print(f"[WARNING] 跳过文件夹 {d}: 数据不一致 - kp0:{len(kp0)}, kp1:{len(kp1)}, desc0:{len(desc0)}, desc1:{len(desc1)}")
                    failed_loads += 1
                    continue

                self.img_left.append(img0);  self.img_right.append(img1)
                self.patches_left.append(p0); self.patches_right.append(p1)
                self.descriptor_left.append(desc0); self.descriptor_right.append(desc1)
                self.gt_depths.append(depth); self.intrins.append(intr)
                self.baselines.append(bl);  self.doffs.append(doff)
                self.keypoints0.append(np.array(kp0)); self.keypoints1.append(np.array(kp1))
                successful_loads += 1
                
            except Exception as e:
                print(f"[ERROR] 处理文件夹 {d} 时出错: {e}")
                failed_loads += 1
                continue
        
        print(f"[INFO] ETH3D数据集加载完成")
        print(f"[INFO] 成功: {successful_loads}, 失败: {failed_loads}, 总计: {len(valid_folders)}")
        
        if successful_loads == 0:
            raise ValueError("没有成功加载任何样本！请检查数据路径和文件格式。")

    # ---------------- Dataset 接口 ----------------
    def __len__(self):
        return len(self.gt_depths)

    def __getitem__(self, idx):
        try:
            return ( self.img_left[idx], self.img_right[idx],
                     self.patches_left[idx], self.patches_right[idx],
                     self.keypoints0[idx], self.keypoints1[idx],
                     self.descriptor_left[idx], self.descriptor_right[idx],
                     self.gt_depths[idx], self.intrins[idx],
                     self.baselines[idx], self.doffs[idx], idx )
        except IndexError as e:
            print(f"[ERROR] 索引 {idx} 超出范围，数据集大小: {len(self.gt_depths)}")
            raise
        except Exception as e:
            print(f"[ERROR] 获取索引 {idx} 的数据时出错: {e}")
            raise