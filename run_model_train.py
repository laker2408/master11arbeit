#!/usr/bin/env python3
"""
run_model_train.py  --  批量调用 train/main_train.py
支持 Steerer 功能 + 多描述子组合
"""

import subprocess, pathlib, sys, os

# ───────── 数据路径 ─────────
ROOT          = "/home/chen/projects/dataset_blend"
NEW_ROOT      = "/home/chen/projects/GazeboRotationPatch"
HPATCHES_ROOT = "/home/chen/projects/hpatches"
SAVE_DIR      = pathlib.Path("/home/chen/projects")
PY            = sys.executable or "python"

# ───────── 训练脚本路径（更新后）─────────
SCRIPT = pathlib.Path(__file__).parent / "train" / "main_train.py"
if not SCRIPT.exists():
    raise FileNotFoundError(f"未找到训练脚本: {SCRIPT}")

# ───────── 通用训练参数 ─────────
COMMON = [
    "--patch_root",      ROOT,
    "--newpatch_root",   NEW_ROOT,
    "--hpatches_root",   HPATCHES_ROOT,
    "--epochs",          "3",
    "--batch",           "32",
    "--lr",              "1e-3",
    "--out",             "256",
    "--margin",          "1.5",
    "--gamma",           "5.0",
    "--crop",            "64",
    "--num_points",      "512",
    "--device",          "cuda",
    "--seed",            "42",
]

# ───────── 描述子列表 ─────────
DESC_LIST = ["2d"]  # 扩展描述子类型

# ───────── Steerer 配置 ─────────
USE_STEERER       = True
STEERER_TYPES     = ["discrete", "continuous"]  # 两种类型都用
MAX_STEERER_POWER = 3

# ───────── 训练组合生成 ─────────
def get_training_configs():
    cfgs = []
    
    for desc in DESC_LIST:
        # 1. 标准版（无steerer）
        cfgs.append(dict(
            name        = f"{desc}_standard",
            desc_types  = desc,
            save_name   = f"model_{desc}_standard.pth",
            extra_args  = [],
        ))
        
        # 2. 两种 Steerer 版本
        if USE_STEERER:
            for steerer_type in STEERER_TYPES:
                cfgs.append(dict(
                    name        = f"{desc}_steerer_{steerer_type}",
                    desc_types  = desc,
                    save_name   = f"model_{desc}_steerer_{steerer_type}.pth",
                    extra_args  = [
                        "--use_steerer",
                        "--steerer_type",      steerer_type,
                        "--max_steerer_power", str(MAX_STEERER_POWER),
                    ],
                ))
    
    return cfgs

# ───────── 主运行逻辑 ─────────
def main():
    configs = get_training_configs()
    total   = len(configs)

    print(f"🚀 开始批量训练，共 {total} 个配置\n")
    print("📂 数据路径:")
    print(f"   - Patch Root:     {ROOT}")
    print(f"   - New Patch Root: {NEW_ROOT}")
    print(f"   - HPatches Root:  {HPATCHES_ROOT}")
    print(f"📁 模型保存路径:      {SAVE_DIR}")
    
    if USE_STEERER:
        print("🎯 Steerer 配置:")
        print(f"   - 类型:        {STEERER_TYPES}")
        print(f"   - 最大幂次:    {MAX_STEERER_POWER}")
        
    print("📋 描述子类型:")
    print(f"   - {DESC_LIST}")
    
    print("\n🔧 训练配置列表:")
    for i, cfg in enumerate(configs, 1):
        print(f"   {i:2d}. {cfg['name']}")
    
    print("\n" + "═"*60)

    for idx, cfg in enumerate(configs, 1):
        print(f"\n[{idx}/{total}] 训练 {cfg['name'].upper()}")
        print("─"*50)

        save_path = SAVE_DIR / cfg["save_name"]
        cmd = [
            PY, str(SCRIPT),
            "--desc_types", cfg["desc_types"],
            "--save",       str(save_path),
            *COMMON,
            *cfg["extra_args"],
        ]

        print("🔧 命令:")
        print(" »", " ".join(cmd), "\n")

        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
            print(result.stdout)
            print(result.stderr)
            if result.returncode != 0:
                raise subprocess.CalledProcessError(result.returncode, cmd)

            print(f"✅ {cfg['name']} 完成")
        except subprocess.CalledProcessError as e:
            print(f"❌ 训练 {cfg['name']} 出错 (exit {e.returncode})")
            
            print("⚠️ 自动继续执行下一个任务。")

    print("\n🎉 全部任务结束")
    print("📋 结果:")
    for cfg in configs:
        ok = (SAVE_DIR / cfg["save_name"]).exists()
        status = "✅" if ok else "❌"
        print(f"   - {cfg['name']:<25}: {status}")

if __name__ == "__main__":
    main()