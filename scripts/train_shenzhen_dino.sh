#!/usr/bin/env bash
# Train MoE expert 3/3: DINO-R50 4-scale (Shenzhen, stratified COCO)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python}"
GPUS="${GPUS:-1}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES
export PYTHONPATH="${ROOT}/nodule_spotter:${PYTHONPATH:-}"

CONFIG="nodule_spotter/configs/dino/shenzhen-dino-4scale_r50_8xb2-12e_coco.py"
WORK_DIR="nodule_spotter_run/shenzhen-dino"

echo "[DINO] root=${ROOT}"
echo "[DINO] GPUS=${GPUS}  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[DINO] config=${CONFIG}"
echo "[DINO] work_dir=${WORK_DIR}"

if [[ "${GPUS}" -gt 1 ]]; then
  bash nodule_spotter/tools/dist_train.sh "${CONFIG}" "${GPUS}" \
    --work-dir "${WORK_DIR}" \
    "$@"
else
  "${PYTHON}" nodule_spotter/train.py "${CONFIG}" \
    --work-dir "${WORK_DIR}" \
    "$@"
fi

echo "[DINO] done. Checkpoints under ${WORK_DIR}/"
