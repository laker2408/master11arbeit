#!/usr/bin/env python3
"""
VGG Dataset Evaluation Script - Debug Version
添加了详细的调试信息和错误处理
"""

import sys
sys.path.append('/home/chen/projects/master')

import os, sys, json, pickle, argparse
from pathlib import Path
from typing import Dict, List, Tuple
import traceback

import cv2
import numpy as np
import torch
from torch import nn
import torchvision.transforms as T
from tqdm import tqdm

# 添加调试信息
def debug_print(msg, level="INFO"):
    print(f"[{level}] {msg}")

def check_file_exists(file_path, description=""):
    if Path(file_path).exists():
        debug_print(f"✅ {description} exists: {file_path}")
        return True
    else:
        debug_print(f"❌ {description} missing: {file_path}", "ERROR")
        return False

# 首先检查导入是否成功
try:
    from models.descriptor_model import MultiDescriptor
    debug_print("✅ MultiDescriptor imported successfully")
except ImportError as e:
    debug_print(f"❌ Failed to import MultiDescriptor: {e}", "ERROR")
    sys.exit(1)

try:
    from models.pointnet_encoder import PointNetPPEncoder
    debug_print("✅ PointNetPPEncoder imported successfully")
except ImportError as e:
    debug_print(f"❌ Failed to import PointNetPPEncoder: {e}", "ERROR")

try:
    from models.image3d_encoder import Image3DEncoder
    debug_print("✅ Image3DEncoder imported successfully")
except ImportError as e:
    debug_print(f"❌ Failed to import Image3DEncoder: {e}", "ERROR")

try:
    from models.steerer import DiscreteSteerer, ContinuousSteerer
    debug_print("✅ Steerer classes imported successfully")
except ImportError as e:
    debug_print(f"❌ Failed to import Steerer classes: {e}", "ERROR")

class DescriptorModel(nn.Module):
    """
    将 MultiDescriptor 包装成"单一分支"模型，专门用于 2D patch 推理
    文件名自动判别分支、维度、steerer 类型
    """
    def __init__(self, ckpt_path: str):
        super().__init__()
        self.ckpt_path = Path(ckpt_path)
        self.name = self.ckpt_path.stem
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        debug_print(f"Loading model: {self.name}")
        debug_print(f"Model path: {self.ckpt_path}")
        debug_print(f"Device: {self.device}")

        # 检查模型文件是否存在
        if not check_file_exists(self.ckpt_path, "Model checkpoint"):
            raise FileNotFoundError(f"Model checkpoint not found: {self.ckpt_path}")

        # 推断输出分支
        self.branch = self._infer_branch(self.name)
        self.out_dim = 512 if 'concat' in self.branch else 256
        debug_print(f"Inferred branch: {self.branch}, output dim: {self.out_dim}")

        # 是否带 steerer
        use_steerer = 'steerer' in self.name
        steerer_type = 'continuous' if 'continuous' in self.name else 'discrete'
        debug_print(f"Use steerer: {use_steerer}, type: {steerer_type}")

        # 构建并加载
        try:
            self.net = MultiDescriptor(
                out_dim=256, use_steerer=use_steerer, steerer_type=steerer_type
            )
            debug_print("✅ MultiDescriptor model created")
        except Exception as e:
            debug_print(f"❌ Failed to create MultiDescriptor: {e}", "ERROR")
            raise

        try:
            state = torch.load(self.ckpt_path, map_location='cpu')
            debug_print(f"✅ Model state loaded, keys: {list(state.keys())[:5]}...")
            self.net.load_state_dict(state, strict=False)
            debug_print("✅ Model state loaded successfully")
        except Exception as e:
            debug_print(f"❌ Failed to load model state: {e}", "ERROR")
            raise

        try:
            self.net.to(self.device).eval()
            debug_print("✅ Model moved to device and set to eval mode")
        except Exception as e:
            debug_print(f"❌ Failed to move model to device: {e}", "ERROR")
            raise

        # 预处理
        self.tf = T.Compose([
            T.ToTensor(),
            T.Resize((64, 64)),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        debug_print(f'✅ Model [{self.name}] loaded successfully | branch={self.branch}')

    @staticmethod
    def _infer_branch(name: str) -> str:
        for b in ['2d', '3d_1', '3d_2', 'fused_1', 'fused_2', 'concat_1', 'concat_2']:
            if b in name:
                return b
        return '2d'

    @torch.no_grad()
    def describe(self, patch: np.ndarray) -> np.ndarray:
        """
        输入 H×W×3 uint8 patch，输出 1×D numpy 描述子
        """
        try:
            x = self.tf(patch).unsqueeze(0).to(self.device)
            out_dict = self.net(x, pts=None)
            desc = out_dict[self.branch].cpu().numpy().astype(np.float32).flatten()
            return desc / np.linalg.norm(desc)
        except Exception as e:
            debug_print(f"❌ Error in describe: {e}", "ERROR")
            return np.zeros(self.out_dim, dtype=np.float32)

def load_regions(reg_file: Path) -> List[Dict]:
    """
    VGG affine 格式：每行 x y a b c (...)
    返回 list[{x,y,a,b,c}]
    """
    debug_print(f"Loading regions from: {reg_file}")
    
    if not check_file_exists(reg_file, "Regions file"):
        return []
    
    try:
        regions = []
        with open(reg_file, 'r') as f:
            lines = f.readlines()
        
        debug_print(f"Regions file has {len(lines)} lines")
        
        # 可能首行是 descriptor_size
        start = 0
        if lines and lines[0].strip().isdigit():
            start = 2
            debug_print(f"Detected descriptor size header, starting from line {start}")
        
        for i, ln in enumerate(lines[start:], start):
            parts = ln.strip().split()
            if len(parts) < 5:
                debug_print(f"Skipping line {i}: insufficient parts ({len(parts)} < 5)")
                continue
            try:
                x, y, a, b, c = map(float, parts[:5])
                regions.append({'x': x, 'y': y, 'a': a, 'b': b, 'c': c})
            except ValueError as e:
                debug_print(f"Error parsing line {i}: {e}", "ERROR")
                continue
        
        debug_print(f"Loaded {len(regions)} regions")
        return regions
    except Exception as e:
        debug_print(f"❌ Error loading regions: {e}", "ERROR")
        return []

def warp_region(reg, H) -> Dict or None:
    """将椭圆 (x,y,a,b,c) 用 3×3 Homography 投影"""
    try:
        x, y, a, b, c = reg['x'], reg['y'], reg['a'], reg['b'], reg['c']
        p = np.array([x, y, 1.])
        p2 = H @ p
        p2 /= p2[2]

        # 椭圆矩阵
        M = np.array([[a, b], [b, c]])
        # 雅可比
        H11, H12, H13 = H[0]
        H21, H22, H23 = H[1]
        H31, H32, H33 = H[2]
        den = (H31 * x + H32 * y + H33)
        J = np.empty((2, 2))
        J[0, 0] = (H11 * den - (H11 * x + H12 * y + H13) * H31) / den**2
        J[0, 1] = (H12 * den - (H11 * x + H12 * y + H13) * H32) / den**2
        J[1, 0] = (H21 * den - (H21 * x + H22 * y + H23) * H31) / den**2
        J[1, 1] = (H22 * den - (H21 * x + H22 * y + H23) * H32) / den**2
        
        M2 = np.linalg.inv(J @ np.linalg.inv(M) @ J.T)
        return {'x': p2[0], 'y': p2[1], 'a': M2[0, 0], 'b': M2[0, 1], 'c': M2[1, 1]}
    except np.linalg.LinAlgError:
        return None
    except Exception as e:
        debug_print(f"Error in warp_region: {e}", "ERROR")
        return None

def overlap_error(r1, r2, n=50):
    """Monte-Carlo IoU → error = 1-IoU"""
    try:
        th = np.linspace(0, 2 * np.pi, n, endpoint=False)
        cs, sn = np.cos(th), np.sin(th)
        
        def pts(r):
            A = np.array([[r['a'], r['b']], [r['b'], r['c']]])
            try:
                L = np.linalg.cholesky(A)
            except np.linalg.LinAlgError:
                return None
            xy = np.linalg.solve(L, np.stack([cs, sn])) + np.array([[r['x']], [r['y']]])
            return xy.T.astype(np.float32)
        
        p1, p2 = pts(r1), pts(r2)
        if p1 is None or p2 is None:
            return 1.0
        
        allp = np.vstack([p1, p2])
        minx, miny = np.floor(allp.min(0) - 2).astype(int)
        maxx, maxy = np.ceil(allp.max(0) + 2).astype(int)
        W, H = maxx - minx + 1, maxy - miny + 1
        
        if W <= 0 or H <= 0 or W > 1024 or H > 1024:
            return 1.0
        
        m1 = np.zeros((H, W), np.uint8)
        m2 = m1.copy()
        cv2.fillPoly(m1, [np.round(p1 - [minx, miny]).astype(np.int32)], 1)
        cv2.fillPoly(m2, [np.round(p2 - [minx, miny]).astype(np.int32)], 1)
        inter = np.logical_and(m1, m2).sum()
        union = np.logical_or(m1, m2).sum()
        return 1.0 if union == 0 else 1 - inter / union
    except Exception as e:
        debug_print(f"Error in overlap_error: {e}", "ERROR")
        return 1.0

def repeatability(reg1, reg2, H12, th=0.4):
    """
    返回 repeat_vec[6], corresp_hist[6], twi(binary NxM), N_common
    """
    try:
        reg2p = [warp_region(r, H12) for r in reg2]
        reg2p = [r for r in reg2p if r is not None]
        N1, N2 = len(reg1), len(reg2p)
        
        if min(N1, N2) == 0:
            return np.zeros(6), np.zeros(6, dtype=int), None, 0
        
        O = np.empty((N1, N2), np.float32)
        for i, r1 in enumerate(reg1):
            for j, r2 in enumerate(reg2p):
                O[i, j] = overlap_error(r1, r2)
        
        # one-to-one
        matched = set()
        used = set()
        for i in range(N1):
            j = np.argmin(O[i])
            if j in used or O[i, j] >= th:
                continue
            matched.add((i, j))
            used.add(j)
        
        sf = len(matched) if matched else min(N1, N2)
        
        bins = np.arange(0.1, 0.7, 0.1)
        hist = [(O < e).sum() for e in bins]
        repeat = 100 * np.array(hist) / sf
        twi = (O < th).astype(np.uint8)
        return repeat, hist, twi, sf
    except Exception as e:
        debug_print(f"Error in repeatability: {e}", "ERROR")
        return np.zeros(6), np.zeros(6, dtype=int), None, 0

class VGGEvaluator:
    def __init__(self, dataset_dir: str, models_dir: str, scenes: List[str]):
        self.dataset = Path(dataset_dir)
        self.scenes = scenes
        self.image_pairs = [(1, i) for i in range(2, 7)]
        
        debug_print(f"Dataset directory: {self.dataset}")
        debug_print(f"Models directory: {models_dir}")
        debug_print(f"Scenes: {scenes}")
        
        # 检查数据集目录
        if not check_file_exists(self.dataset, "Dataset directory"):
            raise FileNotFoundError(f"Dataset directory not found: {self.dataset}")
        
        # 检查模型目录
        models_path = Path(models_dir)
        if not check_file_exists(models_path, "Model path"):
            raise FileNotFoundError(f"Model path not found: {models_path}")

        self.models = {}

        # 判断是目录还是单文件
        if models_path.is_file() and models_path.suffix == '.pth':
            model_files = [models_path]
        elif models_path.is_dir():
            model_files = list(models_path.glob('*.pth'))
        else:
            debug_print(f"❌ Invalid model path: {models_path}", "ERROR")
            model_files = []

        debug_print(f"Found {len(model_files)} model files")
        
        for p in sorted(model_files):
            debug_print(f"Loading model: {p.name}")
            try:
                self.models[p.stem] = DescriptorModel(str(p))
                debug_print(f"✅ Successfully loaded model: {p.stem}")
            except Exception as e:
                debug_print(f'❌ Failed to load {p.name}: {e}', "ERROR")
                traceback.print_exc()
        
        debug_print(f"Successfully loaded {len(self.models)} models")
        if not self.models:
            raise ValueError("No models were successfully loaded!")

    def _eval_pair(self, img1_path, img2_path, reg1_path, reg2_path, H_path, model):
        """评估一对图像"""
        debug_print(f"Evaluating pair: {img1_path.name} vs {img2_path.name}")
        
        # 检查所有必要文件
        files_to_check = [
            (img1_path, "Image 1"),
            (img2_path, "Image 2"),
            (reg1_path, "Regions 1"),
            (reg2_path, "Regions 2"),
            (H_path, "Homography")
        ]
        
        for file_path, description in files_to_check:
            if not check_file_exists(file_path, description):
                debug_print(f"❌ Missing file for pair evaluation: {file_path}", "ERROR")
                return None
        
        try:
            # 加载数据
            img1 = cv2.imread(str(img1_path))
            img2 = cv2.imread(str(img2_path))
            
            if img1 is None or img2 is None:
                debug_print(f"❌ Failed to load images", "ERROR")
                return None
            
            reg1 = load_regions(reg1_path)
            reg2 = load_regions(reg2_path)
            
            if not reg1 or not reg2:
                debug_print(f"❌ No regions loaded", "ERROR")
                return None
            
            H12 = np.loadtxt(H_path)
            debug_print(f"Loaded {len(reg1)} regions from img1, {len(reg2)} from img2")

            # repeatability
            rep, cor_hist, twi, sf = repeatability(reg1, reg2, H12, th=0.4)
            debug_print(f"Repeatability calculated, sf={sf}")

            # 描述子
            desc1 = [model.describe(self._crop(img1, r)) for r in reg1]
            desc2 = [model.describe(self._crop(img2, r)) for r in reg2]
            
            debug_print(f"Generated {len(desc1)} descriptors for img1, {len(desc2)} for img2")
            
            D = np.linalg.norm(np.expand_dims(desc1, 1) - np.expand_dims(desc2, 0), axis=2)
            matches = []
            
            for i in range(len(desc1)):
                idx = np.argsort(D[i])[:2]
                if len(idx) < 2:
                    continue
                if D[i, idx[0]] < 0.8 * D[i, idx[1]]:
                    matches.append((i, idx[0]))
            
            correct = sum(1 for (i, j) in matches if twi is not None and i < twi.shape[0] and j < twi.shape[1] and twi[i, j])
            match_score = 0 if sf == 0 else 100 * correct / sf
            
            debug_print(f"Matches: {len(matches)}, Correct: {correct}, Match score: {match_score:.2f}")

            return {
                'repeat_vec': rep.tolist(),
                'corresp_hist': cor_hist.tolist(),
                'match_score': match_score,
                'num_matches': len(matches),
                'num_regions1': len(reg1),
                'num_regions2': len(reg2)
            }
        except Exception as e:
            debug_print(f"❌ Error in _eval_pair: {e}", "ERROR")
            traceback.print_exc()
            return None

    @staticmethod
    def _crop(img, reg, psz=64):
        """裁剪图像块"""
        try:
            x, y = int(reg['x']), int(reg['y'])
            h, w = img.shape[:2]
            half = psz // 2
            x1, y1 = max(0, x - half), max(0, y - half)
            x2, y2 = min(w, x + half), min(h, y + half)
            patch = img[y1:y2, x1:x2]
            if patch.size == 0:
                patch = np.zeros((psz, psz, 3), np.uint8)
            else:
                patch = cv2.resize(patch, (psz, psz))
            return patch
        except Exception as e:
            debug_print(f"Error in _crop: {e}", "ERROR")
            return np.zeros((psz, psz, 3), np.uint8)

    def _eval_scene(self, scene, model):
        """评估一个场景"""
        debug_print(f"Evaluating scene: {scene}")
        scp = self.dataset / scene
        
        if not check_file_exists(scp, f"Scene directory {scene}"):
            debug_print(f"❌ Scene directory not found: {scp}", "ERROR")
            return {}
        
        scene_res = {}
        for ref, test in self.image_pairs:
            pair_name = f'img{ref}_img{test}'
            debug_print(f"  Processing pair: {pair_name}")
            
            img1 = scp / f'img{ref}.ppm'
            img2 = scp / f'img{test}.ppm'
            reg1 = scp / f'img{ref}.regions'
            reg2 = scp / f'img{test}.regions'
            H = scp / f'H{ref}to{test}p'
            
            # 检查所有必要文件
            if not all(p.exists() for p in [img1, img2, reg1, reg2, H]):
                missing = [str(p) for p in [img1, img2, reg1, reg2, H] if not p.exists()]
                debug_print(f"❌ Missing files for {pair_name}: {missing}", "ERROR")
                continue
            
            result = self._eval_pair(img1, img2, reg1, reg2, H, model)
            if result is not None:
                scene_res[pair_name] = result
                debug_print(f"✅ Successfully evaluated {pair_name}")
            else:
                debug_print(f"❌ Failed to evaluate {pair_name}", "ERROR")
        
        debug_print(f"Scene {scene} completed: {len(scene_res)} pairs evaluated")
        return scene_res

    def run(self, output: str):
        """运行评估"""
        debug_print(f"Starting evaluation, output: {output}")
        
        if not self.models:
            debug_print("❌ No models available for evaluation", "ERROR")
            return
        
        all_res = {}
        for mname, model in self.models.items():
            debug_print(f'\n========== Evaluating model: {mname} ==========')
            res = {}
            
            for sc in self.scenes:
                debug_print(f'🗂 Processing scene: {sc}')
                scene_result = self._eval_scene(sc, model)
                if scene_result:
                    res[sc] = scene_result
                    debug_print(f'✅ Scene {sc} completed with {len(scene_result)} pairs')
                else:
                    debug_print(f'❌ Scene {sc} failed', "ERROR")
            
            all_res[mname] = res
            debug_print(f'Model {mname} completed: {len(res)} scenes processed')
        
        # 保存结果
        try:
            output_path = Path(output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_path, 'w') as f:
                json.dump(all_res, f, indent=2)
            debug_print(f'✅ JSON results saved to {output_path}')
            
            pkl_path = output_path.with_suffix('.pkl')
            with open(pkl_path, 'wb') as f:
                pickle.dump(all_res, f)
            debug_print(f'✅ Pickle results saved to {pkl_path}')
            
            # 生成报告
            report_path = output_path.with_suffix('.txt')
            self._report(all_res, report_path)
            
        except Exception as e:
            debug_print(f"❌ Error saving results: {e}", "ERROR")
            traceback.print_exc()

    def _report(self, res: Dict, txt_path: str):
        """生成报告"""
        try:
            lines = ['VGG-Affine Descriptor Evaluation\n' + '=' * 40 + '\n']
            
            for m, resm in res.items():
                tot_rep = []
                tot_ms = []
                
                for sc, r in resm.items():
                    for pair, v in r.items():
                        if v and 'repeat_vec' in v and 'match_score' in v:
                            tot_rep.append(v['repeat_vec'][2])  # 30% overlap 点
                            tot_ms.append(v['match_score'])
                
                if tot_rep and tot_ms:
                    lines.append(f'{m}: avg repeat@0.3={np.mean(tot_rep):.2f}%, '
                                f'avg match-score={np.mean(tot_ms):.2f}%\n')
                else:
                    lines.append(f'{m}: No valid results\n')
            
            Path(txt_path).write_text(''.join(lines), encoding='utf-8')
            debug_print(f'📄 Report saved to {txt_path}')
            
        except Exception as e:
            debug_print(f"❌ Error generating report: {e}", "ERROR")
            traceback.print_exc()

def main():
    debug_print("Starting VGG evaluation script")
    
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, help='解压后的 VGG 数据集根目录')
    ap.add_argument('--models', required=True, help='存放 *.pth 的目录')
    ap.add_argument('--output', default='eval_results.json', help='输出 JSON')
    ap.add_argument('--scenes', nargs='+', default=['bikes', 'boat', 'graf', 'leuven', 'trees', 'ubc', 'wall', 'bark'])
    args = ap.parse_args()
    
    debug_print(f"Arguments: {args}")
    
    try:
        evaluator = VGGEvaluator(args.dataset, args.models, args.scenes)
        evaluator.run(args.output)
        debug_print("✅ Evaluation completed successfully")
    except Exception as e:
        debug_print(f"❌ Evaluation failed: {e}", "ERROR")
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()