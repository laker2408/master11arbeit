#!/usr/bin/env python3
"""
parallel_gpu_runner.py
支持多GPU并行处理的Dense Stereo批量运行脚本
可以用nohup离线运行，每个GPU处理不同的scene
"""

import subprocess, pathlib, time, argparse, os, json
from tqdm import tqdm
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import logging
from datetime import datetime

# ========== 配置参数 ========== #
SCENES_ROOT = pathlib.Path("/home/chen/projects/master/evl/middlebury/MiddEval3inputdata/trainingF")
SCRIPT_PATH = pathlib.Path("/home/chen/projects/master/evl/middlebury/gen_disp0.py")
PYTHON = "/opt/anaconda3/envs/lightglue/bin/python"

# 日志配置
def setup_logging(log_dir="./logs"):
    """设置日志系统"""
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = f"{log_dir}/stereo_batch_{timestamp}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return log_file

def get_gpu_info():
    """获取GPU信息"""
    try:
        result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', 
                               '--format=csv,noheader,nounits'], 
                              capture_output=True, text=True)
        if result.returncode != 0:
            return []
        
        gpus = []
        for line in result.stdout.strip().split('\n'):
            if line.strip():
                gpu_id, free_mem = line.split(',')
                gpus.append({
                    'id': int(gpu_id.strip()),
                    'free_memory': int(free_mem.strip())
                })
        return gpus
    except Exception as e:
        logging.warning(f"无法获取GPU信息: {e}")
        return []

def process_scene_on_gpu(args):
    """在指定GPU上处理单个场景"""
    scene_path, gpu_id, method, stride, max_disp, process_id = args
    
    scene_name = scene_path.name
    
    # 设置GPU环境变量
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    
    try:
        # 构建命令
        cmd = [
            PYTHON, str(SCRIPT_PATH),
            "--scene", str(scene_path),
            "--method", method,
            "--max_disp", str(max_disp)
        ]
        
        if method == 'sparse_dense':
            cmd.extend(["--stride", str(stride)])
        
        # 记录开始时间
        start_time = time.time()
        
        # 运行命令
        result = subprocess.run(
            cmd, 
            env=env,
            capture_output=True, 
            text=True, 
            check=True
        )
        
        # 计算处理时间
        process_time = time.time() - start_time
        
        # 验证输出文件
        expected_files = []
        if method == 'all':
            expected_files = [
                scene_path / "disp0_sparse_dense.pfm",
                scene_path / "disp0_sift.pfm"
            ]
        else:
            expected_files = [scene_path / f"disp0_{method}.pfm"]
        
        all_generated = all(f.exists() for f in expected_files)
        
        if all_generated:
            logging.info(f"✅ GPU{gpu_id} 完成 {scene_name} ({process_time:.1f}s)")
            return {
                'scene': scene_name,
                'gpu_id': gpu_id,
                'status': 'success',
                'time': process_time,
                'process_id': process_id
            }
        else:
            logging.error(f"❌ GPU{gpu_id} {scene_name} 输出文件未生成")
            return {
                'scene': scene_name,
                'gpu_id': gpu_id,
                'status': 'failed',
                'error': '输出文件未生成',
                'time': process_time,
                'process_id': process_id
            }
            
    except subprocess.CalledProcessError as e:
        error_msg = e.stderr if e.stderr else str(e)
        logging.error(f"❌ GPU{gpu_id} {scene_name} 执行失败: {error_msg}")
        return {
            'scene': scene_name,
            'gpu_id': gpu_id,
            'status': 'failed',
            'error': error_msg,
            'time': 0,
            'process_id': process_id
        }
    except Exception as e:
        logging.error(f"❌ GPU{gpu_id} {scene_name} 发生异常: {str(e)}")
        return {
            'scene': scene_name,
            'gpu_id': gpu_id,
            'status': 'failed',
            'error': str(e),
            'time': 0,
            'process_id': process_id
        }

def run_parallel_gpu_processing(method='sparse_dense', stride=8, max_disp=128, 
                               num_gpus=8, max_workers=None):
    """并行GPU处理主函数"""
    
    # 设置日志
    log_file = setup_logging()
    logging.info(f"开始并行GPU处理，日志文件: {log_file}")
    
    # 验证路径
    if not SCRIPT_PATH.exists():
        logging.error(f"脚本文件不存在: {SCRIPT_PATH}")
        return False
    
    if not SCENES_ROOT.exists():
        logging.error(f"场景目录不存在: {SCENES_ROOT}")
        return False
    
    # 获取场景列表
    scenes = sorted([d for d in SCENES_ROOT.iterdir() 
                    if d.is_dir() and (d / "im0.png").exists()])
    
    if not scenes:
        logging.error(f"在 {SCENES_ROOT} 中未找到有效场景")
        return False
    
    # 获取GPU信息
    gpus = get_gpu_info()
    if not gpus:
        logging.warning("无法获取GPU信息，使用默认GPU配置")
        gpus = [{'id': i, 'free_memory': 0} for i in range(num_gpus)]
    
    available_gpus = [gpu['id'] for gpu in gpus[:num_gpus]]
    logging.info(f"可用GPU: {available_gpus}")
    
    # 分配场景到GPU
    scene_gpu_pairs = []
    for i, scene in enumerate(scenes):
        gpu_id = available_gpus[i % len(available_gpus)]
        scene_gpu_pairs.append((scene, gpu_id, method, stride, max_disp, i))
    
    logging.info(f"共 {len(scenes)} 个场景将在 {len(available_gpus)} 个GPU上处理")
    logging.info(f"方法: {method}, stride: {stride}, max_disp: {max_disp}")
    
    # 设置进程数
    if max_workers is None:
        max_workers = min(len(available_gpus), len(scenes))
    
    logging.info(f"使用 {max_workers} 个并行进程")
    
    # 开始并行处理
    results = []
    start_time = time.time()
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_scene = {
            executor.submit(process_scene_on_gpu, args): args[0].name 
            for args in scene_gpu_pairs
        }
        
        # 收集结果
        for future in as_completed(future_to_scene):
            scene_name = future_to_scene[future]
            try:
                result = future.result()
                results.append(result)
                
                # 实时显示进度
                completed = len(results)
                total = len(scenes)
                progress = completed / total * 100
                logging.info(f"进度: {completed}/{total} ({progress:.1f}%)")
                
            except Exception as e:
                logging.error(f"处理 {scene_name} 时发生异常: {e}")
                results.append({
                    'scene': scene_name,
                    'gpu_id': -1,
                    'status': 'failed',
                    'error': str(e),
                    'time': 0,
                    'process_id': -1
                })
    
    # 统计结果
    total_time = time.time() - start_time
    successful = [r for r in results if r['status'] == 'success']
    failed = [r for r in results if r['status'] == 'failed']
    
    logging.info("=" * 60)
    logging.info("处理完成统计:")
    logging.info(f"  总场景数: {len(scenes)}")
    logging.info(f"  成功: {len(successful)} ({len(successful)/len(scenes)*100:.1f}%)")
    logging.info(f"  失败: {len(failed)} ({len(failed)/len(scenes)*100:.1f}%)")
    logging.info(f"  总耗时: {total_time:.1f}s")
    
    if successful:
        avg_time = sum(r['time'] for r in successful) / len(successful)
        logging.info(f"  平均处理时间: {avg_time:.1f}s/场景")
    
    # 保存详细结果
    results_file = f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(results_file, 'w') as f:
        json.dump({
            'summary': {
                'total_scenes': len(scenes),
                'successful': len(successful),
                'failed': len(failed),
                'total_time': total_time,
                'method': method,
                'stride': stride,
                'max_disp': max_disp,
                'num_gpus': len(available_gpus)
            },
            'results': results
        }, f, indent=2)
    
    logging.info(f"详细结果已保存到: {results_file}")
    
    # 显示失败的场景
    if failed:
        logging.warning("失败场景:")
        for r in failed[:10]:  # 只显示前10个
            logging.warning(f"  {r['scene']}: {r['error']}")
        if len(failed) > 10:
            logging.warning(f"  ... 还有 {len(failed)-10} 个失败场景")
    
    return len(successful) == len(scenes)

def create_nohup_script(method='sparse_dense', stride=8, max_disp=128, num_gpus=8):
    """创建nohup运行脚本"""
    script_content = f"""#!/bin/bash
# 自动生成的nohup运行脚本
# 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

echo "开始GPU并行处理..."
echo "时间: $(date)"
echo "方法: {method}"
echo "GPU数量: {num_gpus}"

# 运行并行处理
{PYTHON} {__file__} \\
    --method {method} \\
    --stride {stride} \\
    --max_disp {max_disp} \\
    --num_gpus {num_gpus} \\
    --max_workers {num_gpus}

echo "处理完成时间: $(date)"
"""
    
    script_file = f"run_stereo_nohup_{method}.sh"
    with open(script_file, 'w') as f:
        f.write(script_content)
    
    # 添加执行权限
    os.chmod(script_file, 0o755)
    
    print(f"✅ nohup脚本已创建: {script_file}")
    print(f"运行命令: nohup ./{script_file} > stereo_output.log 2>&1 &")
    print(f"查看进度: tail -f stereo_output.log")
    
    return script_file

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='GPU并行Dense Stereo处理')
    parser.add_argument('--method', choices=['true_dense', 'sparse_dense', 'sift', 'all'], 
                       default='sparse_dense', help='方法选择')
    parser.add_argument('--stride', type=int, default=8, help='稀疏采样步长')
    parser.add_argument('--max_disp', type=int, default=128, help='最大视差')
    parser.add_argument('--num_gpus', type=int, default=8, help='使用的GPU数量')
    parser.add_argument('--max_workers', type=int, default=None, help='最大并行进程数')
    parser.add_argument('--create_nohup', action='store_true', help='创建nohup脚本')
    
    args = parser.parse_args()
    
    if args.create_nohup:
        # 创建nohup脚本
        create_nohup_script(
            method=args.method,
            stride=args.stride,
            max_disp=args.max_disp,
            num_gpus=args.num_gpus
        )
    else:
        # 直接运行并行处理
        success = run_parallel_gpu_processing(
            method=args.method,
            stride=args.stride,
            max_disp=args.max_disp,
            num_gpus=args.num_gpus,
            max_workers=args.max_workers
        )
        
        exit(0 if success else 1)