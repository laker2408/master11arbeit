#!/usr/bin/env bash
set -euo pipefail

# ---- 路径与超参 ----
PROJECT_DIR="/home/chen/projects/master"
DATA_ROOT="/home/chen/projects/GazeboRotationPatch"
CKPT="/home/chen/projects/third_party/hardnet/pretrained/6Brown/hardnetBr6.pth"

EPOCHS=80
BATCH_SIZE=256
LR_MODEL=1e-5
LR_STEERER=1e-4
WEIGHT_DECAY=1e-4
GRAD_CLIP=1.0
FREEZE_EPOCHS=1
MARGIN=1.0
GAMMA=5
BATCH_REDUCE="min"

OUT_ROOT="${PROJECT_DIR}/checkpoints_seq"
LOG_ROOT="${PROJECT_DIR}/logs_seq"
mkdir -p "${OUT_ROOT}" "${LOG_ROOT}"

ts() { date +"%Y-%m-%d %H:%M:%S"; }

run_job () {
  local gpu="$1" loss="$2" case="$3" seed="$4"
  local tag="${loss}_${case}_e${EPOCHS}_bs${BATCH_SIZE}_s${seed}"
  local outdir="${OUT_ROOT}/${tag}"
  local logfile="${LOG_ROOT}/${tag}.txt"
  mkdir -p "${outdir}"

  local baseline_flag="" att_flag=""
  case "${case}" in
    baseline) baseline_flag="--baseline" ;;
    att1)     att_flag="--att 1" ;;
    att2)     att_flag="--att 2" ;;
    att3)     att_flag="--att 3" ;;
    *) echo "[ERR] unknown case: ${case}" >&2; exit 1 ;;
  esac

  echo "[`ts`] START: GPU=${gpu} | ${loss} | ${case} | seed=${seed} | log=${logfile}"
  CUDA_VISIBLE_DEVICES="${gpu}" nohup \
    python3 "${PROJECT_DIR}/train.py" \
      --data-root "${DATA_ROOT}" \
      --ckpt "${CKPT}" \
      --out-dir "${outdir}" \
      --batch-size "${BATCH_SIZE}" \
      --epochs "${EPOCHS}" \
      --seed "${seed}" \
      --device cuda \
      --num-workers 4 \
      --freeze-epochs "${FREEZE_EPOCHS}" \
      --lr-model "${LR_MODEL}" \
      --lr-steerer "${LR_STEERER}" \
      --weight-decay "${WEIGHT_DECAY}" \
      --grad-clip "${GRAD_CLIP}" \
      --ortho-reg 0 \
      --loss-type "${loss}" \
      --margin "${MARGIN}" \
      --gamma "${GAMMA}" \
      --batch-reduce "${BATCH_REDUCE}" \
      ${baseline_flag} ${att_flag} \
      > "${logfile}" 2>&1
  echo "[`ts`] DONE : ${tag}"
}

queue_gpu5 () {
  run_job 5 triplet_margin         baseline 0
  run_job 5 focal_triplet_weighted baseline 1
  run_job 5 triplet_margin         att1     2
  run_job 5 focal_triplet_weighted att1     3
  echo "[`ts`] GPU5 queue finished."
}

queue_gpu6 () {
  run_job 6 triplet_margin         att2 4
  run_job 6 focal_triplet_weighted att2 5
  run_job 6 triplet_margin         att3 6
  run_job 6 focal_triplet_weighted att3 7
  echo "[`ts`] GPU6 queue finished."
}

# ---- 并发启动两条“顺序队列” ----
cd "${PROJECT_DIR}"
# 关键点：在当前 shell 中开两个子进程后台跑，不用再起新的 bash -c，
# 这样子进程能继承到上面定义的函数。
( queue_gpu5 ) > "${LOG_ROOT}/_queue_gpu5_runner.log" 2>&1 &
( queue_gpu6 ) > "${LOG_ROOT}/_queue_gpu6_runner.log" 2>&1 &

echo "[`ts`] Dual queues launched. Logs at: ${LOG_ROOT}"
