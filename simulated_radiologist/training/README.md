# Finetuning DAM

This folder contains a minimal training pipeline for the DAM (Describe
Anything Model) checkpoint shipped in this repo. It is intended for
**domain adaptation** — e.g. teaching DAM to describe lung nodules in the
style your radiology team prefers — not for pretraining DAM from scratch.

> **Just want to USE the production model?** See the **Production Guide**
> at the top of [`TRAINING_NOTES.md`](TRAINING_NOTES.md). It tells you which
> checkpoint to load (`checkpoints/dam_lung_pathology_v5/final`), which
> command runs production inference (`python training/production_infer.py
> --image X.png --mask X.png`), and the expected per-axis numbers.
> Don't read the rest of this README unless you're training a new model.

> **Reading the experiment history?** [`TRAINING_NOTES.md`](TRAINING_NOTES.md)
> is the linear post-mortem of the v2 → v3 → v4 → v5 → v6e3 chain, with
> all 9 integration bugs and the diagnoses behind every failed experiment.
> The "Cross-cutting lessons" section near the bottom is the highest-density
> distillation of what we learned.

## How DAM is built

DAM is a LLaVA-style VLM with one extra component (the **context provider**)
that fuses full-image features with focal-crop features via cross-attention.
The full forward path is:

```
(image_pil, mask_pil)
        │
        ▼
get_image_tensor()                              # dam/describe_anything_model.py
        │  produces [1, 8, H, W]:
        │      channels 0-3 = full RGB + mask
        │      channels 4-7 = focal-crop RGB + mask
        ▼
LlavaLlamaModel.forward(input_ids, images, ...)
 ├── vision_tower(images[:, :4])                # SigLIP, takes 4-ch input
 ├── context_provider(full_feat, 8-ch concat)   # cross-attn fusion
 ├── mm_projector(fused_feat)                   # MLP → llm_hidden_size
 └── llm.forward(inputs_embeds, labels)         # LLaMA causal LM, returns CE loss
```

The model already exposes `tune_language_model`, `tune_vision_tower`,
`tune_mm_projector`, `tune_context_provider` flags via `freezed_module_patch()`
in `dam/model/llava_arch.py`. The training script sets these flags **and**
toggles `requires_grad` on the underlying parameters so the optimizer agrees.

`save_pretrained` is partitioned per-component, so a finetuned checkpoint
loads back via `DescribeAnythingModel(model_path=output_dir, ...)` with no
extra glue.

## Three finetuning tiers

| Tier | What's trained | Trainable params (~) | When to use |
|---|---|---|---|
| **A — default** | `mm_projector` + `context_provider` | ~50 M | < 5 k samples; you only want to change *how the masked region is grounded into the LLM context*. Vision tower and LLM stay frozen → zero risk of catastrophic forgetting. |
| **B — `--use-lora`** | A + LoRA on LLM attention (`q/k/v/o_proj`) | ~70 M | A few k samples, you want the LLM to also pick up domain vocabulary (radiology phrasing, anatomy terms). |
| **C — `--tune-llm`** | A + full LLM | ~3 B | 10 k+ samples, multi-GPU, real budget. Provided as an escape hatch. |

The vision tower is **always frozen by default**. Unfreezing it (`--tune-vision-tower`)
is rarely the right call: SigLIP needs millions of image-text pairs to move
meaningfully and is more likely to degrade than improve on small medical sets.

### Why projector + context_provider is the right default

The lung dataset's hardest gap is *spatial grounding* — telling the LLM
"this exact region of the image, please". That information flows entirely
through the context provider (which decides how the focal crop's tokens
attend back to the full image) and the projector (which adapts vision
features into LLM embedding space). Training just these two modules:

* preserves the LLM's general language ability (no forgetting)
* preserves SigLIP's feature space (no representation drift)
* updates the parts most directly responsible for region-level descriptions
* fits comfortably on a single 24 GB GPU at batch 4-8

## Dataset format

A JSONL manifest, one record per line:

```json
{"image": "case0001.png", "mask": "case0001.png", "caption": "Solid nodule in the right upper lobe..."}
{"image": "case0002.png", "caption": "..."}
```

* `image` — filename, joined with `--images-dir`
* `mask`  — filename joined with `--masks-dir`. Optional; defaults to `image`.
* `caption` — gold target text the model should learn to produce
* `prompt` — *(optional)* per-sample instruction. If absent, the same lung
  radiology prompt used at inference time is used.

For the lung-nodule dataset specifically, `build_lung_manifest_from_gt.py`
parses `tabular_info_eng.xlsx` and renders structured-prose captions
matching the v2-v6e3 training distribution. **`split_manifest_from_coco.py`
folds COCO train∪val into `lung_train_split.jsonl` and keeps COCO test as
`lung_eval_split.jsonl`** (shared held-out test with stage-1/3). Stage-1
detection still trains/validates on separate COCO splits. `paraphrase_captions.py`
(used by v3+) calls an LLM to generate 5x paraphrases per **train** caption —
see TRAINING_NOTES for the rationale and the normalization rules.

**Mask convention (stage 2):**
- **Train / finetune**: GT masks (`shenzhen_processed/masks` or `beida_processed/masks`)
- **Pipeline inference / eval**: PRED masks from `nodule_spotter.evaluate_detection --save-predictions`
  on the COCO test split (`--coco-ann .../instances_test.json`)

## Usage

### Tier A (default — single GPU)

```bash
cd simulated_radiologist
CUDA_VISIBLE_DEVICES=0 python training/train.py \
    --model-path checkpoints/DAM-3B \
    --manifest ../shenzhen_processed/lung_train_paraphrased.jsonl \
    --images-dir ../shenzhen_processed/images \
    --masks-dir ../shenzhen_processed/masks \
    --output-dir checkpoints/dam_lung_tierA \
    --batch-size 4 --num-epochs 3 --lr 1e-4 \
    --gradient-checkpointing
```

```bash
CUDA_VISIBLE_DEVICES=0 python training/production_infer.py \
  --model-path checkpoints/dam_lung_tierA/final \
  --manifest training/lung_eval_split.jsonl \
  --out-jsonl /tmp/tierA_predictions.jsonl \
  --images-dir ../shenzhen_processed/images \
  --masks-dir ../nodule_spotter_eval/shenzhen_moe
```

### Tier B (LoRA)

```bash
python training/train.py \
    --manifest training/lung_train.jsonl \
    --images-dir ... --masks-dir ... \
    --output-dir checkpoints/dam_lung_tierB \
    --batch-size 4 --num-epochs 3 --lr 2e-4 \
    --use-lora --lora-r 16 --lora-alpha 32 \
    --gradient-checkpointing
```

LoRA uses `peft.inject_adapter_in_model` (in-place) rather than wrapping
`model.llm` in a `PeftModel` — the latter would break
`self.llm.model.embed_tokens(...)` calls inside `llava_arch.py`.

### Tier C (full LLM)

```bash
torchrun --nproc_per_node=4 training/train.py \
    --manifest training/lung_train.jsonl \
    --images-dir ... --masks-dir ... \
    --output-dir checkpoints/dam_lung_tierC \
    --tune-llm \
    --batch-size 1 --grad-accum 8 \
    --num-epochs 2 --lr 2e-5 \
    --gradient-checkpointing
```

### Reload a finetuned checkpoint

```python
from dam import DescribeAnythingModel
dam = DescribeAnythingModel(
    model_path="checkpoints/dam_lung_tierA/final",
    conv_mode="v1",
    prompt_mode="full+focal_crop",
)
```

For inference and evaluation on a finetuned checkpoint, use the canonical
production scripts (which encode the BF16 + greedy lessons learned in v6c):

```bash
# Single-sample inference
python training/production_infer.py \
    --model-path checkpoints/dam_lung_tierA/final \
    --image case.png --mask case.png

# Batched inference on a manifest
python training/production_infer.py \
    --model-path checkpoints/dam_lung_tierA/final \
    --manifest training/lung_eval_split.jsonl \
    --out-jsonl /tmp/preds.jsonl

# Full per-axis evaluation against ground truth
python training/evaluate_finetuned.py \
    --model-path checkpoints/dam_lung_tierA/final \
    --temperature 0.0 --top-p 1.0 --dtype bf16 \
    --out-csv /tmp/eval.csv
```

## Files in this directory

### Core training pipeline

| File | Purpose |
|---|---|
| `train.py` | Training entry point. Loads DAM, applies tier-A/B/C freezing config, optionally injects LoRA, optional **v6f `--axis-heads`**, runs HF `Trainer`, saves a partitioned checkpoint (+ `axis_heads.pt`). |
| `dataset.py` | `LungCaptionDataset` — reads the JSONL manifest, calls `dam.get_image_tensor` so preprocessing is bit-exact with inference. Also defines the inverse-frequency weighted sampler used by v4. Attaches `axis_labels` for v6f. |
| `collate.py` | `DAMCollator` — builds `input_ids` / `labels` / `attention_mask` (bool!) / `images`, masking everything before the assistant response so the loss only sees the caption. Optional `include_axis_labels` for v6f. |
| `axis_vocab.py` / `axis_heads.py` | **v6f**: shared axis vocab + linear heads on pooled mm_projector features (CE/BCE). |
| `merge_lora_into_checkpoint.py` | Recovery / adapter-swap tool. Given a `lora_adapter/` directory, rebuilds a clean merged DAM checkpoint on top of base DAM-3B. |

### Inference & evaluation

| File | Purpose |
|---|---|
| `production_infer.py` | **Canonical production inference entry point.** Hard-codes BF16 + greedy + v5 default. Single-sample or batch JSONL modes. Use this — never call DAM directly from production code. |
| `evaluate_finetuned.py` | Structured 178-sample eval with per-axis F1/accuracy. Always run with `--temperature 0.0 --top-p 1.0 --dtype bf16`. |
| `evaluate_axis_heads.py` | **v6f**: discriminative head-only metrics (no LM generation). |
| `vision_ablation.py` | Diagnostic: re-runs inference with the image tensor zeroed and reports per-axis agreement with the real-image pass. The most useful diagnostic we built — exposed the v6c BF16 noise floor problem. |

### Data preparation

| File | Purpose |
|---|---|
| `build_lung_manifest_from_gt.py` | Parses `tabular_info_eng.xlsx`, normalizes fields, renders structured-prose captions, writes JSONL manifest. |
| `split_manifest_from_coco.py` | **Canonical** train/val/test split aligned with `{shenzhen,beida}_coco`. |
| `split_manifest.py` | Thin wrapper that forwards to the COCO splitter. |
| `paraphrase_captions.py` | Threaded GPT-4o paraphrase pipeline with normalization rules + verbatim-token validation. Produces `lung_train_paraphrased.jsonl`. |

### Manifests (JSONL data)

| File | Records | Notes |
|---|---|---|
| `lung_train.jsonl` | all captioned | Full captioned set (no split). |
| `lung_train_split.jsonl` | ≈ coco train∪val | COCO train+val ∩ captions. Train DAM with **GT** masks. |
| `lung_eval_split.jsonl` | ≈ coco test | COCO `instances_test.json` ∩ captions. **Shared test** across stages; infer with **PRED** masks. |
| `lung_train_paraphrased.jsonl` | 5× train | Paraphrases of `lung_train_split` only. |

### Documentation & evidence

| File | Purpose |
|---|---|
| `TRAINING_NOTES.md` | The full experiment log (v2 → v6e3) + Production Guide + cross-cutting lessons. Read this before running new experiments. |
| `eval_v5_bf16.csv` | Production-baseline 178-sample predictions. Diff new experiments against this. |
| `eval_v6e3_bf16.csv` | Preserved as evidence of the failed token-restricted-SFT experiment. |

## Things this script intentionally does NOT do

* **No DeepSpeed / FSDP**. HF `Trainer` + `torchrun` is enough for Tier A/B
  on the scale this repo deals with. Add it later if Tier C on >4 GPUs
  becomes a bottleneck.
* **No held-out eval loop during training**. Evaluation is a separate step
  via `evaluate_finetuned.py`. See the v6c lesson on why FP16 inference must
  be avoided.
* **No data augmentation**. Mask geometry is information; flipping/cropping
  it out of sync with the image would silently corrupt training. If you do
  add augmentation later, do it on `(image, mask)` pairs jointly *before*
  `get_image_tensor`.
