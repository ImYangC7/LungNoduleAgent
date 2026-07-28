"""Vision-ablation diagnostic for the finetuned DAM checkpoint.

Hypothesis we're testing: the model has learned the caption prior and is
ignoring the image. If true, replacing the image tensor with zeros should
leave the predictions essentially unchanged.

Method:
  1. Load the finetuned checkpoint.
  2. For N holdout samples, run greedy generation TWICE:
       (a) with the real image tensor
       (b) with the same call path but image_tensor.zero_()'d
     Greedy (temperature=0, top_p=1, num_beams=1) makes the result deterministic
     so any difference is attributable to the image input alone.
  3. Parse both outputs into the structured axes (lobe / density / morphology
     / margin / interface / adjacent / bronchial_sign / air_cavity) using the
     same parser as evaluate_finetuned.py.
  4. Report:
       - per-axis "% predictions identical between real and zeroed image"
       - prediction-distribution shift between the two conditions
       - a few side-by-side examples

Interpretation:
  - >= 90% identical on every axis  → model is NOT using the image; shortcut
    learning. Fix on the loss/text side (caption diversification, lower LoRA
    rank, briefly unfreeze context_provider).
  - 50-90% identical               → image is partially used; some real
    grounding exists but the prior dominates. Class-imbalance + min_box
    fixes are still on the table.
  - <  50% identical               → model is using the image normally;
    failure mode is something else (resolution, label quality, etc).

Usage:
  cd simulated_radiologist
  python training/vision_ablation.py \
      --model-path checkpoints/dam_lung_pathology_v5/final \
      --eval-manifest training/lung_eval_split.jsonl \
      --dtype bf16
"""
import argparse
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, HERE)

import torch
from PIL import Image

from evaluate_finetuned import parse_caption  # reuse the same parser


def patch_zero_image_tensor(dam):
    """Monkey-patch dam.get_image_tensor so that any tensor it produces is
    immediately zeroed. We keep the shape / dtype / device exactly so the
    rest of the pipeline (vision_tower, mm_projector, context_provider) is
    unaffected. Returns the original method so we can restore it.
    """
    original = dam.get_image_tensor

    def zeroed(image_pil, mask_pil, crop_mode, crop_mode2):
        t = original(image_pil, mask_pil, crop_mode, crop_mode2)
        return torch.zeros_like(t)

    dam.get_image_tensor = zeroed
    return original


def axis_diff(a, b):
    """Return True if the structured-field value differs between two parses."""
    return a != b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--eval-manifest", default="training/lung_eval_split.jsonl")
    ap.add_argument("--images-dir", default="/home/gyf/yc/lnagent/shenzhen_processed/images")
    ap.add_argument("--masks-dir",  default="/home/gyf/yc/lnagent/shenzhen_processed/masks")
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16"])
    args = ap.parse_args()

    from dam import DescribeAnythingModel, disable_torch_init

    records = [json.loads(l) for l in open(args.eval_manifest)]
    if args.limit:
        records = records[: args.limit]
    print(f"[ablation] {len(records)} samples from {args.eval_manifest}")

    print(f"[load] {args.model_path}")
    disable_torch_init()
    dam = DescribeAnythingModel(
        model_path=args.model_path,
        conv_mode="v1",
        prompt_mode="full+focal_crop",
    )

    if args.dtype == "bf16":
        print("[dtype] casting model + image pipeline to bf16")
        dam.model.to(dtype=torch.bfloat16)
        for sub in (dam.model.get_vision_tower(), dam.model.get_mm_projector(),
                    dam.model.get_context_provider()):
            if sub is not None:
                sub.to(dtype=torch.bfloat16)
        _orig_get_image_tensor = dam.get_image_tensor
        def _bf16_get(image_pil, mask_pil, crop_mode, crop_mode2):
            return _orig_get_image_tensor(image_pil, mask_pil, crop_mode, crop_mode2).to(dtype=torch.bfloat16)
        dam.get_image_tensor = _bf16_get

    # Greedy decoding so the only nondeterminism source removed is the image.
    gen_kwargs = dict(
        temperature=0.0,
        top_p=1.0,
        num_beams=1,
        max_new_tokens=args.max_new_tokens,
    )

    # ------- pass 1: real image -------
    real_outs = []
    print("\n[pass 1] real image")
    for i, r in enumerate(records):
        img = Image.open(os.path.join(args.images_dir, r["image"])).convert("RGB")
        msk = Image.open(os.path.join(args.masks_dir,  r["mask"])).convert("L")
        query = f"<image>\n{r['prompt']}"
        try:
            out = dam.get_description(img, msk, query, **gen_kwargs)
        except Exception as e:
            out = f"__ERROR__: {type(e).__name__}: {e}"
        real_outs.append(out)
        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(records)}]", flush=True)

    # ------- pass 2: zeroed image -------
    print("\n[pass 2] zeroed image (same prompts, same masks-on-disk read but tensor zeroed)")
    restore = patch_zero_image_tensor(dam)
    try:
        zero_outs = []
        for i, r in enumerate(records):
            img = Image.open(os.path.join(args.images_dir, r["image"])).convert("RGB")
            msk = Image.open(os.path.join(args.masks_dir,  r["mask"])).convert("L")
            query = f"<image>\n{r['prompt']}"
            try:
                out = dam.get_description(img, msk, query, **gen_kwargs)
            except Exception as e:
                out = f"__ERROR__: {type(e).__name__}: {e}"
            zero_outs.append(out)
            if (i + 1) % 10 == 0:
                print(f"  [{i+1}/{len(records)}]", flush=True)
    finally:
        dam.get_image_tensor = restore

    # ------- compare -------
    real_parsed = [parse_caption(s) for s in real_outs]
    zero_parsed = [parse_caption(s) for s in zero_outs]

    axes = ["lobe", "density", "morphology", "margin", "air_cavity",
            "interface", "adjacent", "bronchial_sign"]

    print("\n" + "=" * 72)
    print("PER-AXIS AGREEMENT (real-image pred  vs  zeroed-image pred)")
    print("=" * 72)
    print(f"{'axis':<16} {'%identical':>12}  {'real-mode':<28}  {'zero-mode':<28}")
    for ax in axes:
        n = len(records)
        same = sum(1 for r, z in zip(real_parsed, zero_parsed)
                   if r.get(ax) == z.get(ax))
        pct = 100 * same / n
        rmode = Counter(str(p.get(ax)) for p in real_parsed).most_common(1)[0]
        zmode = Counter(str(p.get(ax)) for p in zero_parsed).most_common(1)[0]
        print(f"{ax:<16} {pct:>11.1f}%  "
              f"{rmode[0][:26]:<28}  {zmode[0][:26]:<28}")

    # Exact-string equality (whole sentence) — the harshest test.
    exact_same = sum(1 for r, z in zip(real_outs, zero_outs) if r.strip() == z.strip())
    print(f"\nExact-string equality (full caption identical): "
          f"{exact_same}/{len(records)} ({100*exact_same/len(records):.0f}%)")

    # Show a handful of side-by-side examples — the qualitative read is often
    # more persuasive than the numbers, especially the first time you see it.
    print("\n" + "=" * 72)
    print("SAMPLES (first 5)")
    print("=" * 72)
    for i in range(min(5, len(records))):
        print(f"\n--- {records[i]['image']} ---")
        print(f"GT   : {records[i]['caption']}")
        print(f"REAL : {real_outs[i]}")
        print(f"ZERO : {zero_outs[i]}")

    # Aggregate verdict.
    print("\n" + "=" * 72)
    print("VERDICT")
    print("=" * 72)
    avg_agree = 100 * sum(
        sum(1 for r, z in zip(real_parsed, zero_parsed) if r.get(ax) == z.get(ax))
        for ax in axes
    ) / (len(axes) * len(records))
    print(f"average per-axis agreement: {avg_agree:.1f}%")
    if avg_agree >= 90:
        print(">>> Model is essentially ignoring the image (shortcut learning).")
        print(">>> Fix on loss/text side: caption paraphrasing, lower LoRA rank,")
        print(">>> brief context_provider unfreeze.")
    elif avg_agree >= 60:
        print(">>> Model uses image weakly. Class-imbalance / resolution fixes ")
        print(">>> are still relevant but won't be sufficient on their own.")
    else:
        print(">>> Model is genuinely conditioning on the image. Mode collapse ")
        print(">>> in eval is likely a class-imbalance / sampler problem.")


if __name__ == "__main__":
    main()
