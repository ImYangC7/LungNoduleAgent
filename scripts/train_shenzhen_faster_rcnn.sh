#!/usr/bin/env bash
# Train MoE expert 2/3: Faster R-CNN-R50 (Shenzhen, stratified COCO)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python}"
GPUS="${GPUS:-1}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES
export PYTHONPATH="${ROOT}/nodule_spotter:${PYTHONPATH:-}"

CONFIG="nodule_spotter/configs/faster_rcnn/shenzhen-faster-rcnn_r50_fpn_1x_coco.py"
WORK_DIR="nodule_spotter_run/shenzhen-faster-rcnn"

echo "[Faster R-CNN] root=${ROOT}"
echo "[Faster R-CNN] GPUS=${GPUS}  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[Faster R-CNN] config=${CONFIG}"
echo "[Faster R-CNN] work_dir=${WORK_DIR}"

if [[ "${GPUS}" -gt 1 ]]; then
  bash nodule_spotter/tools/dist_train.sh "${CONFIG}" "${GPUS}" \
    --work-dir "${WORK_DIR}" \
    --amp \
    "$@"
else
  "${PYTHON}" nodule_spotter/train.py "${CONFIG}" \
    --work-dir "${WORK_DIR}" \
    --amp \
    "$@"
fi

echo "[Faster R-CNN] done. Checkpoints under ${WORK_DIR}/"
