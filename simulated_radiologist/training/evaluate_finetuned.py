"""Structured evaluation of a finetuned DAM checkpoint on the held-out split.

Pipeline:
  1. Load the eval manifest (with GT captions we built from the xlsx).
  2. Run the finetuned model on each (image, mask) pair.
  3. Parse BOTH the GT and predicted captions into axis dicts using the same
     controlled vocabulary.
  4. Compute per-axis accuracy + mode-collapse diagnostic (what fraction of
     predictions are the majority class of each axis).

Axes evaluated:
  * lobe            (5-way: right upper / right middle / right lower / left upper / left lower)
  * density         (3-way: ground-glass / part-solid / solid)
  * morphology      (2-way: round-to-oval / irregular)
  * margin_set      (multi-label: lobulation / nodule sign / none)
  * air_cavity      (multi-label: air bronchogram / cavity / calcification / none)
  * bronchial_sign  (boolean)
  * interface_set   (multi-label: well defined / smooth and sharp / spiculation / fibrous cord / acute-angle tapered)
  * adjacent_set    (multi-label: vascular convergence / pleural indentation / none)

Usage:
  # Training-style eval with GT masks (upper bound):
  python training/evaluate_finetuned.py \
      --model-path checkpoints/dam_lung_pathology_v5/final \
      --eval-manifest ../shenzhen_processed/lung_eval_split.jsonl \
      --images-dir ../shenzhen_processed/images \
      --masks-dir  ../shenzhen_processed/masks \
      --temperature 0.0 --top-p 1.0 --dtype bf16 \
      --out-csv training/eval_v5_bf16.csv

  # Pipeline eval with PRED masks from nodule_spotter (stage-1 test):
  python training/evaluate_finetuned.py \
      --model-path checkpoints/dam_lung_tierA/final \
      --eval-manifest ../shenzhen_processed/lung_eval_split.jsonl \
      --images-dir ../shenzhen_processed/images \
      --masks-dir  ../nodule_spotter_eval/shenzhen_test_pred \
      --temperature 0.0 --top-p 1.0 --dtype bf16

Eval manifests MUST come from COCO test
(``split_manifest_from_coco.py`` → lung_eval_split.jsonl).
"""
import argparse
import json
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, REPO_ROOT)


# -------------------- parsing --------------------

LOBES = ["right upper lobe", "right middle lobe", "right lower lobe",
         "left upper lobe", "left lower lobe"]
DENSITIES = ["ground-glass", "part-solid", "solid"]
MORPHS = ["round-to-oval", "irregular"]
MARGIN_POS = ["lobulation", "nodule sign"]
AIR_CAV = ["air bronchogram", "cavity", "calcification"]
INTERFACE = ["well defined", "smooth and sharp", "spiculation",
             "fibrous-cord", "acute-angle tapered"]
ADJACENT = ["vascular convergence", "pleural indentation"]


def parse_caption(cap: str) -> dict:
    """Best-effort extraction of structured fields from a rendered caption.
    The predicted text may not exactly match our template — we search for
    known phrases and record presence/absence rather than parsing a strict
    grammar. This is robust to mild phrasing drift by the model.
    """
    c = cap.lower()
    out = {}

    # LOBE: first matching phrase wins.
    out["lobe"] = next((lo for lo in LOBES if lo in c), None)

    # DENSITY
    out["density"] = next((d for d in DENSITIES if d in c), None)

    # MORPHOLOGY — "round-to-oval" or "irregular"
    out["morphology"] = next((m for m in MORPHS if m in c), None)

    # MARGIN: presence set
    # Negatives handled via explicit "no specific features" detection.
    if "no specific features" in c:
        out["margin"] = frozenset()
    else:
        out["margin"] = frozenset(m for m in MARGIN_POS if m in c)

    # AIR / CAVITY / CALCIFICATION
    if "no air bronchogram or cavity" in c:
        out["air_cavity"] = frozenset()
    else:
        out["air_cavity"] = frozenset(
            v for v in AIR_CAV
            if (v + " is present" in c or v + " is present" in c or ("present" in c and v in c))
        )
        # fallback — if the simple rule missed but the phrase appears in a
        # positive context
        if not out["air_cavity"]:
            if "air bronchogram is present" in c: out["air_cavity"] |= {"air bronchogram"}
            if "cavity is present" in c and "no air bronchogram or cavity" not in c:
                out["air_cavity"] |= {"cavity"}

    # BRONCHIAL SIGN
    out["bronchial_sign"] = "bronchial sign is observed" in c

    # INTERFACE descriptors
    iface = set()
    for v in INTERFACE:
        if v in c:
            iface.add(v)
    # Disambiguate "well defined" inside bigger phrases (it's rarely false positive here)
    out["interface"] = frozenset(iface)

    # ADJACENT
    if "no adjacent changes" in c:
        out["adjacent"] = frozenset()
    else:
        out["adjacent"] = frozenset(a for a in ADJACENT if a in c)

    return out


# -------------------- scoring --------------------

def score_axis(gt_list, pred_list, axis):
    """For a categorical axis, return accuracy + per-class confusion."""
    correct = 0
    confusion = Counter()  # (gt, pred) → count
    for g, p in zip(gt_list, pred_list):
        gv = g.get(axis)
        pv = p.get(axis)
        if gv == pv: correct += 1
        confusion[(str(gv), str(pv))] += 1
    return correct / max(len(gt_list), 1), confusion


def score_set_axis(gt_list, pred_list, axis):
    """For a set-valued axis, Jaccard + exact-match + per-element precision/recall."""
    jaccard_sum = 0.0
    exact = 0
    tp = fp = fn = 0
    for g, p in zip(gt_list, pred_list):
        gs = g.get(axis) or frozenset()
        ps = p.get(axis) or frozenset()
        if gs == ps: exact += 1
        union = gs | ps
        inter = gs & ps
        jaccard_sum += (len(inter) / len(union)) if union else 1.0
        tp += len(inter)
        fp += len(ps - gs)
        fn += len(gs - ps)
    n = max(len(gt_list), 1)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec  = tp / (tp + fn) if (tp + fn) else 0.0
    f1   = 2*prec*rec / (prec + rec) if (prec + rec) else 0.0
    return {"jaccard": jaccard_sum/n, "exact": exact/n, "precision": prec, "recall": rec, "f1": f1}


def mode_collapse_rate(pred_list, axis, mode_value):
    """Fraction of predictions equal to the majority class. High value = model is biased toward the prior."""
    n = len(pred_list)
    return sum(1 for p in pred_list if p.get(axis) == mode_value) / max(n, 1)


def resolve_input_path(directory, filename):
    """Resolve older uppercase manifest entries against lowercase PNG assets."""
    exact = os.path.join(directory, filename)
    if os.path.exists(exact):
        return exact
    lower = os.path.join(directory, filename.lower())
    return lower if filename.lower() != filename and os.path.exists(lower) else exact


# -------------------- main --------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--eval-manifest", default="training/lung_eval_split.jsonl",
                    help="COCO-aligned TEST split (lung_eval_split.jsonl).")
    ap.add_argument("--images-dir", default="/home/gyf/yc/lnagent/shenzhen_processed/images")
    ap.add_argument("--masks-dir",  default="/home/gyf/yc/lnagent/shenzhen_processed/masks",
                    help="GT masks for oracle eval, or nodule_spotter PRED masks "
                         "for end-to-end pipeline eval.")
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--top-p", type=float, default=0.5)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16"],
                    help="Inference dtype. bf16 has 8x lower mantissa noise "
                         "than fp16 and is the right choice when the model's "
                         "visual signal magnitude is comparable to fp16's "
                         "GEMM-tile-selection nondeterminism.")
    args = ap.parse_args()

    import torch
    from dam import DescribeAnythingModel, disable_torch_init
    from PIL import Image

    records = [json.loads(l) for l in open(args.eval_manifest)]
    if args.limit: records = records[: args.limit]
    print(f"[eval] {len(records)} samples from {args.eval_manifest}")

    print(f"[load] {args.model_path}")
    disable_torch_init()
    dam = DescribeAnythingModel(
        model_path=args.model_path, conv_mode="v1", prompt_mode="full+focal_crop",
    )

    if args.dtype == "bf16":
        # DAM hardcodes fp16 in model_utils + describe_anything_model. Override
        # both: cast model parameters in-place, and monkey-patch get_image_tensor
        # so the input pipeline emits bf16 instead of fp16. We do this AFTER load
        # rather than passing torch_dtype at load time because DAM's
        # build_llm_and_tokenizer internally casts submodules to fp16
        # unconditionally.
        print("[dtype] casting model + image pipeline to bf16")
        dam.model.to(dtype=torch.bfloat16)
        # Make sure individual submodules that DAM cast separately also flip.
        if dam.model.get_vision_tower() is not None:
            dam.model.get_vision_tower().to(dtype=torch.bfloat16)
        if dam.model.get_mm_projector() is not None:
            dam.model.get_mm_projector().to(dtype=torch.bfloat16)
        if dam.model.get_context_provider() is not None:
            dam.model.get_context_provider().to(dtype=torch.bfloat16)

        _orig_get_image_tensor = dam.get_image_tensor

        def get_image_tensor_bf16(image_pil, mask_pil, crop_mode, crop_mode2):
            t = _orig_get_image_tensor(image_pil, mask_pil, crop_mode, crop_mode2)
            return t.to(dtype=torch.bfloat16)

        dam.get_image_tensor = get_image_tensor_bf16

    gts, preds, out_rows = [], [], []
    for i, r in enumerate(records):
        img = Image.open(resolve_input_path(args.images_dir, r["image"])).convert("RGB")
        msk = Image.open(resolve_input_path(args.masks_dir, r["mask"])).convert("L")
        query = f"<image>\n{r['prompt']}"
        try:
            out = dam.get_description(
                img, msk, query,
                temperature=args.temperature, top_p=args.top_p,
                max_new_tokens=args.max_new_tokens,
            )
        except Exception as e:
            out = f"__ERROR__: {type(e).__name__}: {e}"
        gt_parsed = parse_caption(r["caption"])
        pr_parsed = parse_caption(out)
        gts.append(gt_parsed); preds.append(pr_parsed)
        out_rows.append({
            "image": r["image"],
            "gt": r["caption"],
            "pred": out,
        })
        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{len(records)}]", flush=True)

    # ----- per-axis scoring -----
    print("\n" + "=" * 64)
    print("PER-AXIS METRICS")
    print("=" * 64)
    for axis in ["lobe", "density", "morphology"]:
        acc, conf = score_axis(gts, preds, axis)
        # Find the mode of the GT distribution so we can report "how much
        # of the prediction set collapsed to the GT mode".
        gt_vals = Counter(g.get(axis) for g in gts)
        gt_mode, gt_mode_n = gt_vals.most_common(1)[0]
        pred_vals = Counter(p.get(axis) for p in preds)
        pred_mode, pred_mode_n = pred_vals.most_common(1)[0]
        print(f"\n[{axis}]  accuracy={acc*100:.1f}%")
        print(f"  GT   mode: {gt_mode!r:28s} ({gt_mode_n}/{len(gts)}, {gt_mode_n/len(gts)*100:.0f}%)")
        print(f"  PRED mode: {pred_mode!r:28s} ({pred_mode_n}/{len(gts)}, {pred_mode_n/len(gts)*100:.0f}%)")
        print(f"  pred dist: {dict(pred_vals.most_common())}")
    for axis in ["margin", "air_cavity", "interface", "adjacent"]:
        m = score_set_axis(gts, preds, axis)
        print(f"\n[{axis}]  jaccard={m['jaccard']*100:.1f}%  exact={m['exact']*100:.1f}%  "
              f"P={m['precision']*100:.1f}%  R={m['recall']*100:.1f}%  F1={m['f1']*100:.1f}%")
    # bronchial sign
    gt_bs = [g.get("bronchial_sign") for g in gts]
    pr_bs = [p.get("bronchial_sign") for p in preds]
    acc = sum(1 for a, b in zip(gt_bs, pr_bs) if a == b) / len(gts)
    print(f"\n[bronchial_sign]  accuracy={acc*100:.1f}%  "
          f"GT pos={sum(gt_bs)}/{len(gts)}  PRED pos={sum(pr_bs)}/{len(gts)}")

    if args.out_csv:
        import csv
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["image", "gt", "pred"])
            w.writeheader()
            w.writerows(out_rows)
        print(f"\n[save] predictions → {args.out_csv}")


if __name__ == "__main__":
    main()
