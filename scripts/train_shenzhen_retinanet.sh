#!/usr/bin/env bash
# Train MoE expert 1/3: RetinaNet-R18 (Shenzhen, stratified COCO)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python}"
GPUS="${GPUS:-1}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES
export PYTHONPATH="${ROOT}/nodule_spotter:${PYTHONPATH:-}"

CONFIG="nodule_spotter/configs/retinanet/shenzhen-retinanet_r18_fpn_1x_coco.py"
WORK_DIR="nodule_spotter_run/shenzhen-retinanet"

echo "[RetinaNet] root=${ROOT}"
echo "[RetinaNet] GPUS=${GPUS}  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[RetinaNet] config=${CONFIG}"
echo "[RetinaNet] work_dir=${WORK_DIR}"

if [[ "${GPUS}" -gt 1 ]]; then
  bash nodule_spotter/tools/dist_train.sh "${CONFIG}" "${GPUS}" \
    --work-dir "${WORK_DIR}" \
    "$@"
else
  "${PYTHON}" nodule_spotter/train.py "${CONFIG}" \
    --work-dir "${WORK_DIR}" \
    "$@"
fi

echo "[RetinaNet] done. Checkpoints under ${WORK_DIR}/"
