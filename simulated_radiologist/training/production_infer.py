"""Production inference for the lung-nodule DAM checkpoint.

Hardcoded constraints (do not loosen without re-reading TRAINING_NOTES.md):
  * Always bf16 — fp16 washes out trained visual signal (v6c lesson #7).
  * Always greedy decoding (temperature=0) — sampling ≤0.5 collapses to modal answers.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, REPO_ROOT)

# Production defaults — every value here is load-bearing. Don't loosen them
# without re-reading TRAINING_NOTES.md and re-running the 178-sample eval.
DEFAULT_MODEL = "checkpoints/dam_lung_pathology_v5/final"
DEFAULT_IMAGES_DIR = "./shenzhen_processed/images"
DEFAULT_MASKS_DIR = "./shenzhen_processed/masks"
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


def load_dam_bf16(model_path: str):
    """Load DAM checkpoint and cast model + image pipeline to bf16 post-construction."""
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


def infer_single(model_path: str, image_path: str, mask_path: str,
                 prompt: str = DEFAULT_PROMPT, max_new_tokens: int = 256) -> str:
    """Load checkpoint and run inference on one (image, mask) pair."""
    dam = load_dam_bf16(model_path)
    return infer_one(dam, image_path, mask_path, prompt, max_new_tokens)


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
    ap.add_argument("--masks-dir",  default=DEFAULT_MASKS_DIR)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    args = ap.parse_args()

    if not args.image and not args.manifest:
        ap.error("Provide either --image (single mode) or --manifest (batch mode).")
    if args.manifest and not args.out_jsonl:
        ap.error("--manifest requires --out-jsonl to write predictions to.")

    print(f"[load] {args.model_path} (bf16)", file=sys.stderr)
    dam = load_dam_bf16(args.model_path)

    if args.image:
        # Single-sample mode → caption to stdout.
        if not args.mask:
            args.mask = args.image
        out = infer_one(
            dam,
            os.path.join(args.images_dir, args.image),
            os.path.join(args.masks_dir, args.mask),
            max_new_tokens=args.max_new_tokens,
        )
        print(out)
        return

    # Batch mode.
    records = [json.loads(l) for l in open(args.manifest) if l.strip()]
    print(f"[batch] {len(records)} records → {args.out_jsonl}", file=sys.stderr)
    with open(args.out_jsonl, "w") as fout:
        for i, r in enumerate(records):
            try:
                pred = infer_one(
                    dam,
                    os.path.join(args.images_dir, r["image"]),
                    os.path.join(args.masks_dir, r.get("mask", r["image"])),
                    prompt=r.get("prompt") or DEFAULT_PROMPT,
                    max_new_tokens=args.max_new_tokens,
                )
            except Exception as e:
                pred = f"__ERROR__: {type(e).__name__}: {e}"
            row = dict(r)
            row["pred"] = pred
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            if (i + 1) % 20 == 0:
                print(f"  [{i+1}/{len(records)}]", file=sys.stderr, flush=True)
    print(f"[done] wrote {len(records)} predictions → {args.out_jsonl}", file=sys.stderr)


if __name__ == "__main__":
    main()
