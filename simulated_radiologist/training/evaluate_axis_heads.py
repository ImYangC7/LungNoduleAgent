"""Evaluate v6f axis classification heads (no LM generation).

Loads a DAM checkpoint + ``final/axis_heads.pt``, runs
``encode_images_with_context`` → mean-pool → heads, and reports per-axis
accuracy / element accuracy against ``parse_caption`` GT.

Usage (from simulated_radiologist/):

    CUDA_VISIBLE_DEVICES=0 python training/evaluate_axis_heads.py \\
        --model-path checkpoints/dam_lung_v6f/final \\
        --eval-manifest ../shenzhen_processed/lung_eval_split.jsonl \\
        --images-dir ../shenzhen_processed/images \\
        --masks-dir ../shenzhen_processed/masks \\
        --dtype bf16
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

import torch
from PIL import Image
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, HERE)

from dam import DescribeAnythingModel, disable_torch_init  # noqa: E402
from evaluate_finetuned import parse_caption  # noqa: E402
from axis_heads import AxisClassificationHeads, pool_visual_features  # noqa: E402
from axis_vocab import (  # noqa: E402
    CATEGORICAL_AXES,
    IGNORE_INDEX,
    MULTI_LABEL_AXES,
    decode_categorical,
    decode_multilabel,
    encode_axes,
)


def load_heads(path: str, device: torch.device) -> AxisClassificationHeads:
    ckpt = torch.load(path, map_location="cpu")
    hidden = int(ckpt.get("hidden_size", 2560))
    dropout = float(ckpt.get("dropout", 0.0))
    heads = AxisClassificationHeads(hidden_size=hidden, dropout=dropout)
    heads.load_state_dict(ckpt["state_dict"])
    heads.to(device=device, dtype=torch.float32)
    heads.eval()
    return heads


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--eval-manifest", required=True)
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--masks-dir", required=True)
    ap.add_argument("--heads-path", default=None,
                    help="Defaults to {model-path}/axis_heads.pt")
    ap.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    heads_path = args.heads_path or os.path.join(args.model_path, "axis_heads.pt")
    if not os.path.isfile(heads_path):
        raise SystemExit(f"axis heads not found: {heads_path}")

    disable_torch_init()
    dam = DescribeAnythingModel(model_path=args.model_path, conv_mode="v1")
    model = dam.model
    device = next(model.parameters()).device

    if args.dtype == "bf16":
        model = model.to(dtype=torch.bfloat16)
        for name in ("vision_tower", "mm_projector", "context_provider"):
            mod = getattr(model, name, None)
            if mod is not None:
                mod.to(dtype=torch.bfloat16)
    elif args.dtype == "fp16":
        model = model.half()

    heads = load_heads(heads_path, device)

    records = [json.loads(l) for l in open(args.eval_manifest) if l.strip()]
    if args.limit:
        records = records[: args.limit]

    cat_correct = Counter()
    cat_total = Counter()
    ml_correct = Counter()
    ml_total = Counter()

    for rec in tqdm(records, desc="axis-heads"):
        img = Image.open(os.path.join(args.images_dir, rec["image"])).convert("RGB")
        msk = Image.open(
            os.path.join(args.masks_dir, rec.get("mask", rec["image"]))
        ).convert("L")
        image_tensor = dam.get_image_tensor(img, msk)  # [1, 8, H, W]
        if args.dtype == "bf16":
            image_tensor = image_tensor.to(dtype=torch.bfloat16)
        elif args.dtype == "fp16":
            image_tensor = image_tensor.half()

        pooled = pool_visual_features(model, image_tensor).float()
        logits = heads(pooled)
        gt = encode_axes(parse_caption(rec["caption"]))

        for axis in CATEGORICAL_AXES:
            target = int(gt[axis].item())
            if target == IGNORE_INDEX:
                continue
            pred = int(logits[axis].argmax(dim=-1).item())
            cat_total[axis] += 1
            cat_correct[axis] += int(pred == target)

        for axis in MULTI_LABEL_AXES:
            target = gt[axis]
            pred = (logits[axis].sigmoid() >= 0.5).float().cpu()
            ml_total[axis] += target.numel()
            ml_correct[axis] += int((pred == target).sum().item())

    print("\n" + "=" * 64)
    print("V6F AXIS-HEAD METRICS (discriminative, no LM)")
    print("=" * 64)
    for axis in CATEGORICAL_AXES:
        n = cat_total[axis]
        acc = cat_correct[axis] / max(n, 1)
        print(f"[{axis}]  accuracy={acc*100:.1f}%  (n={n})")
    for axis in MULTI_LABEL_AXES:
        n = ml_total[axis]
        acc = ml_correct[axis] / max(n, 1)
        print(f"[{axis}]  element-acc={acc*100:.1f}%  (elements={n})")


if __name__ == "__main__":
    main()
