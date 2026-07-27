"""Canonical production inference for the lung-nodule DAM checkpoint.

This is the SINGLE entry point that should be used for any non-experimental
inference call. It encodes the production lessons from the v2-v6e3
experiment chain so future users can't accidentally re-introduce the
mistakes we already paid for:

  * Always loads v5 (or whatever --model-path overrides it to), the
    documented best checkpoint per TRAINING_NOTES.md.

  * **Always** runs in bf16. fp16 inference washes out the trained
    visual signal due to GEMM-tile-selection nondeterminism on the same
    order of magnitude as the trained logit gaps (v6c lesson #7). There
    is no --dtype flag here on purpose — fp16 is wrong, and we don't want
    to make wrong easy.

  * **Always** uses greedy decoding (temperature=0, top_p=1). Any
    sampling temperature ≤ 0.5 sharpens logits enough to wash small
    visual signals into a global modal answer (cross-cutting lesson #1).
    This is hard-coded for the same reason: we don't want a tempting
    foot-gun.

  * Optional **nodule_sizer** (LungNoduleAgent Stage-2): measure long/short
    diameter from the mask (caliper long + ellipse short) and write
    ``long_diameter_cm`` / ``short_diameter_cm`` into the output JSONL.
    With ``--append-size-suffix`` (default ON) the paper size sentence is
    appended to the DAM caption.

  * Two input modes:
      (a) single sample:  --image X.png --mask X.png  → caption to stdout
      (b) batch:          --manifest pairs.jsonl --out-jsonl out.jsonl
          where pairs.jsonl is one record per line with "image" and "mask"
          fields. The "prompt" field is optional; if absent, the same
          radiology prompt used at training time is applied.

Usage:
  # single sample
  python training/production_infer.py \\
      --image P0001201-1.png --mask P0001201-1.png

  # batch — TRAIN-time style (GT masks); for pipeline use PRED --masks-dir
  python training/production_infer.py \\
      --manifest ../shenzhen_processed/lung_eval_split.jsonl \\
      --images-dir ../shenzhen_processed/images \\
      --masks-dir  ../nodule_spotter_eval/shenzhen_test_pred \\
      --out-jsonl /tmp/test_predictions.jsonl

Splits come from COCO (``split_manifest_from_coco.py``):
  train → lung_train_split.jsonl (+ paraphrased) with GT masks
  test  → lung_eval_split.jsonl with PRED masks at inference
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, ".."))
LNAGENT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO_ROOT)
# Repo root so ``import nodule_sizer`` resolves (ported from LungNoduleAgent).
if LNAGENT_ROOT not in sys.path:
    sys.path.insert(0, LNAGENT_ROOT)

# Production defaults — every value here is load-bearing. Don't loosen them
# without re-reading TRAINING_NOTES.md and re-running the 178-sample eval.
DEFAULT_MODEL = "checkpoints/dam_lung_pathology_v5/final"
DEFAULT_IMAGES_DIR = "/home/gyf/yc/lnagent/shenzhen_processed/images"
DEFAULT_MASKS_DIR = "/home/gyf/yc/lnagent/shenzhen_processed/masks"
DEFAULT_PROMPT = (
    "Prompt: Prompt: Given a medical image of lung, describe the lung nodule in the masked region.\n"
    "Objective: \n"
    " - Describe the annotated abnormality.\n"
    " - Refer precisely to both the type of finding and its anatomical location.\n"
    " - Mimic professional radiology reporting style.\n"
    "Output Format: \n"
    " - Write a single paragraph of 3 - 6 sentences in formal radiological style.\n"
    " - Avoid speculative language (\"might, \"could\"); be definitive based on provided information.\n"
    " - Do not mention non - annotated findings (no bulleted lists)."
)


def resolve_input_path(directory: str, filename: str) -> str:
    """Resolve a manifest filename against case-sensitive local storage."""
    exact = os.path.join(directory, filename)
    if os.path.exists(exact):
        return exact
    lower = os.path.join(directory, filename.lower())
    return lower if filename.lower() != filename and os.path.exists(lower) else exact


def measure_mask_size(mask_path: str, pixel_spacing_cm: float):
    """Return (NoduleSize|None, size_fields dict)."""
    from nodule_sizer.measure import measure_nodule, size_to_dict

    if not mask_path or not os.path.exists(mask_path):
        return None, size_to_dict(None)
    try:
        size = measure_nodule(mask_path, pixel_spacing_cm=pixel_spacing_cm)
    except Exception as e:
        print(f"[sizer] failed on {mask_path}: {e}", file=sys.stderr)
        return None, size_to_dict(None)
    return size, size_to_dict(size)


def load_dam_bf16(model_path: str):
    """Load a DAM checkpoint and cast model + image pipeline to bf16.

    Encapsulates the bf16 cast pattern from evaluate_finetuned.py so that
    every production inference call gets it identically. The cast must
    happen AFTER load because DAM's build_llm_and_tokenizer hardcodes
    fp16 internally — we override post-construction.
    """
    import torch
    from dam import DescribeAnythingModel, disable_torch_init

    disable_torch_init()
    dam = DescribeAnythingModel(
        model_path=model_path, conv_mode="v1", prompt_mode="full+focal_crop",
    )

    # Cast model + each submodule that DAM loaded separately.
    dam.model.to(dtype=torch.bfloat16)
    for getter in ("get_vision_tower", "get_mm_projector", "get_context_provider"):
        sub = getattr(dam.model, getter)()
        if sub is not None:
            sub.to(dtype=torch.bfloat16)

    # Monkey-patch the image pipeline so input tensors come out as bf16
    # rather than the fp16 default. Without this, every forward starts
    # with an automatic fp16→bf16 cast that throws away precision and
    # introduces inconsistent rounding across processes.
    _orig = dam.get_image_tensor
    def get_image_tensor_bf16(image_pil, mask_pil, crop_mode, crop_mode2):
        return _orig(image_pil, mask_pil, crop_mode, crop_mode2).to(dtype=torch.bfloat16)
    dam.get_image_tensor = get_image_tensor_bf16

    return dam


def infer_one(dam, image_path: str, mask_path: str, prompt: str = DEFAULT_PROMPT,
              max_new_tokens: int = 256) -> str:
    """Run greedy bf16 inference on a single (image, mask) pair."""
    from PIL import Image
    img = Image.open(image_path).convert("RGB")
    msk = Image.open(mask_path).convert("L")
    return dam.get_description(
        img, msk, f"<image>\n{prompt}",
        # Hard-coded greedy. See module docstring for why.
        temperature=0.0, top_p=1.0,
        max_new_tokens=max_new_tokens,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-path", default=DEFAULT_MODEL,
                    help=f"Default: {DEFAULT_MODEL} (the v5 production checkpoint).")
    # single-sample mode
    ap.add_argument("--image", help="Filename inside --images-dir for a single sample.")
    ap.add_argument("--mask",  help="Filename inside --masks-dir for a single sample.")
    # batch mode
    ap.add_argument("--manifest", help="JSONL of {image, mask, prompt?} records.")
    ap.add_argument("--out-jsonl", help="Where to write predictions in batch mode.")
    # paths
    ap.add_argument("--images-dir", default=DEFAULT_IMAGES_DIR)
    ap.add_argument(
        "--masks-dir",
        default=DEFAULT_MASKS_DIR,
        help="Directory of masks. Use GT masks for training-style runs; "
             "use nodule_spotter PRED masks (same filenames) for pipeline "
             "inference on the COCO test split.",
    )
    ap.add_argument("--max-new-tokens", type=int, default=256)
    # nodule_sizer (LungNoduleAgent Stage-2)
    ap.add_argument(
        "--measure-size",
        dest="measure_size",
        action="store_true",
        default=True,
        help="Measure long/short diameter from mask via nodule_sizer (default ON).",
    )
    ap.add_argument(
        "--no-measure-size",
        dest="measure_size",
        action="store_false",
        help="Disable nodule size measurement.",
    )
    ap.add_argument(
        "--pixel-spacing-cm",
        type=float,
        default=0.02806,
        help="Pixel spacing for cm conversion (Shenzhen default 0.02806).",
    )
    ap.add_argument(
        "--append-size-suffix",
        dest="append_size_suffix",
        action="store_true",
        default=True,
        help="Append paper size sentence to DAM caption (default ON).",
    )
    ap.add_argument(
        "--no-append-size-suffix",
        dest="append_size_suffix",
        action="store_false",
        help="Do not append size sentence to the caption.",
    )
    args = ap.parse_args()

    if not args.image and not args.manifest:
        ap.error("Provide either --image (single mode) or --manifest (batch mode).")
    if args.manifest and not args.out_jsonl:
        ap.error("--manifest requires --out-jsonl to write predictions to.")

    print(f"[load] {args.model_path} (bf16)", file=sys.stderr)
    if args.measure_size:
        print(
            f"[sizer] ON  spacing={args.pixel_spacing_cm} cm/px  "
            f"append_suffix={args.append_size_suffix}",
            file=sys.stderr,
        )
    dam = load_dam_bf16(args.model_path)

    if args.image:
        # Single-sample mode → caption to stdout.
        if not args.mask:
            args.mask = args.image
        image_path = resolve_input_path(args.images_dir, args.image)
        mask_path = resolve_input_path(args.masks_dir, args.mask)
        out = infer_one(
            dam,
            image_path,
            mask_path,
            max_new_tokens=args.max_new_tokens,
        )
        if args.measure_size:
            _size, fields = measure_mask_size(mask_path, args.pixel_spacing_cm)
            suffix = fields.get("size_suffix")
            if args.append_size_suffix and suffix:
                out = out.rstrip() + "  " + suffix
            print(out)
            print(
                f"[sizer] long={fields.get('long_diameter_cm')} cm  "
                f"short={fields.get('short_diameter_cm')} cm  "
                f"area_px={fields.get('area_px')}",
                file=sys.stderr,
            )
        else:
            print(out)
        return

    # Batch mode.
    records = [json.loads(l) for l in open(args.manifest) if l.strip()]
    print(f"[batch] {len(records)} records → {args.out_jsonl}", file=sys.stderr)
    with open(args.out_jsonl, "w") as fout:
        for i, r in enumerate(records):
            mask_path = resolve_input_path(
                args.masks_dir, r.get("mask", r["image"])
            )
            size_fields = {}
            try:
                pred = infer_one(
                    dam,
                    resolve_input_path(args.images_dir, r["image"]),
                    mask_path,
                    prompt=r.get("prompt") or DEFAULT_PROMPT,
                    max_new_tokens=args.max_new_tokens,
                )
            except Exception as e:
                pred = f"__ERROR__: {type(e).__name__}: {e}"
            if args.measure_size:
                _size, size_fields = measure_mask_size(
                    mask_path, args.pixel_spacing_cm
                )
                suffix = size_fields.get("size_suffix")
                if (
                    args.append_size_suffix
                    and suffix
                    and not str(pred).startswith("__ERROR__")
                ):
                    pred = pred.rstrip() + "  " + suffix
            row = dict(r)
            row["pred"] = pred
            row.update(size_fields)
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            if (i + 1) % 20 == 0:
                print(f"  [{i+1}/{len(records)}]", file=sys.stderr, flush=True)
    print(f"[done] wrote {len(records)} predictions → {args.out_jsonl}", file=sys.stderr)


if __name__ == "__main__":
    main()
