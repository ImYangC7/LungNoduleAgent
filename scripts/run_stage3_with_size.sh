#!/usr/bin/env bash
# Stage ③ Doctor Agents — MAS with size in STRUCTURED_FACTS.
# Usage:
#   bash scripts/run_stage3_with_size.sh              # GT size JSONL, smoke limit=5
#   bash scripts/run_stage3_with_size.sh full         # full eval
#   JSONL=/tmp/tierA_predictions.jsonl MASKS=nodule_spotter_eval/shenzhen_test_pred \
#     bash scripts/run_stage3_with_size.sh full       # e2e pred size + PRED masks
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:-smoke}"
JSONL="${JSONL:-shenzhen_processed/lung_eval_split_with_size.jsonl}"
IMAGES="${IMAGES:-shenzhen_processed/images}"
MASKS="${MASKS:-shenzhen_processed/masks}"
GT="${GT:-shenzhen_processed/lung_class.xlsx}"
CONFIG="${CONFIG:-lung_agents/config.yaml}"
RUN_NAME="${RUN_NAME:-stage3_with_size_${MODE}}"
JUDGE_MODELS="${JUDGE_MODELS:-qwen3.7-flash-2026-07-15,qwen3.7-plus,qwen3.7-plus-2026-05-26}"

LIMIT_ARGS=()
CONCURRENCY=4
if [[ "$MODE" == "smoke" ]]; then
  LIMIT_ARGS=(--limit "${LIMIT:-5}")
  CONCURRENCY=1
fi

python -m lung_agents.main \
  --config "$CONFIG" \
  --jsonl "$JSONL" \
  --images "$IMAGES" \
  --masks "$MASKS" \
  --gt "$GT" \
  --mode mas \
  --judge-models "$JUDGE_MODELS" \
  --debate-style summary \
  --max-rounds 3 \
  --concurrency "$CONCURRENCY" \
  "${LIMIT_ARGS[@]}" \
  --use-scaffold \
  --include-size \
  --graphrag-backend null \
  --causal-explain \
  --out-dir lung_agents_runs \
  --run-name "$RUN_NAME"
