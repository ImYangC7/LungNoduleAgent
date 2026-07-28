#!/usr/bin/env bash
# Upload RetinaNet / Faster R-CNN / DINO best checkpoints to Hugging Face.
# Requires a WRITE token:  hf auth login
# Usage (from lnagent repo root):
#   bash scripts/upload_spotter_to_hf.sh [HF_USER]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HF_USER="${1:-cjxmoonback}"
REPO_ID="${HF_USER}/lnagent-nodule-spotter"

cd "$ROOT"

ROLE="$(python - <<'PY'
from huggingface_hub import whoami
auth = whoami().get("auth") or {}
tok = auth.get("accessToken") or {}
print(tok.get("role") or "unknown")
PY
)"
if [[ "$ROLE" != "write" && "$ROLE" != "fineGrained" ]]; then
  echo "ERROR: current HF token role='$ROLE' (need write)."
  echo "Create a Write token at https://huggingface.co/settings/tokens"
  echo "then run:  hf auth login"
  exit 1
fi

echo "Creating repo $REPO_ID ..."
hf repos create "$REPO_ID" --type model --exist-ok || \
  hf repo create "$REPO_ID" --type model --exist-ok

TMP_README="$(mktemp)"
cat > "$TMP_README" <<EOF
---
license: other
tags:
  - object-detection
  - mmdetection
  - lung-nodule
  - medical-imaging
library_name: mmdet
---

# LNAGENT Nodule Spotter (Shenzhen)

MMDetection checkpoints for LungNoduleAgent Stage-1 (RetinaNet / Faster R-CNN / DINO).

| Path | Weight | Config |
| --- | --- | --- |
| \`retinanet/\` | \`best_coco_bbox_mAP_epoch_100.pth\` | \`shenzhen-retinanet_r18_fpn_1x_coco.py\` |
| \`faster-rcnn/\` | \`best_coco_bbox_mAP_epoch_26.pth\` | \`shenzhen-faster-rcnn_r50_fpn_1x_coco.py\` |
| \`dino/\` | \`best_coco_bbox_mAP_epoch_12.pth\` | \`shenzhen-dino-4scale_r50_8xb2-12e_coco.py\` |

\`\`\`bash
hf download ${REPO_ID} --local-dir ./lnagent-nodule-spotter
\`\`\`

Medical research use only; not for clinical diagnosis.
EOF

hf upload "$REPO_ID" "$TMP_README" README.md
rm -f "$TMP_README"

upload_pair() {
  local sub="$1" weight="$2" cfg="$3"
  echo ">>> $sub"
  hf upload "$REPO_ID" "$weight" "${sub}/$(basename "$weight")"
  hf upload "$REPO_ID" "$cfg" "${sub}/$(basename "$cfg")"
}

upload_pair retinanet \
  nodule_spotter_run/shenzhen-retinanet/best_coco_bbox_mAP_epoch_100.pth \
  nodule_spotter_run/shenzhen-retinanet/shenzhen-retinanet_r18_fpn_1x_coco.py

upload_pair faster-rcnn \
  nodule_spotter_run/shenzhen-faster-rcnn/best_coco_bbox_mAP_epoch_26.pth \
  nodule_spotter_run/shenzhen-faster-rcnn/shenzhen-faster-rcnn_r50_fpn_1x_coco.py

upload_pair dino \
  nodule_spotter_run/shenzhen-dino/best_coco_bbox_mAP_epoch_12.pth \
  nodule_spotter_run/shenzhen-dino/shenzhen-dino-4scale_r50_8xb2-12e_coco.py

echo "Done: https://huggingface.co/${REPO_ID}"
