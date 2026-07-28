# DAM Finetuning Notes — debugging the first end-to-end run

This document records what broke when bringing up the first real DAM
finetuning run on the lung-nodule dataset, why it broke, and the fixes
that landed. It is intentionally written as a post-mortem so the next
person to touch this code (likely future-me) can read it linearly and
understand the design decisions without re-deriving them.

## Production Guide (read me first)

If you only want to USE the model — not train it, not understand how we
got here — read this section and stop. The rest of the document is
chronological experiment history.

**Production checkpoint**: `checkpoints/dam_lung_pathology_v5/final`.

This is the v5 checkpoint, used in BF16 inference. It is the strongest
result we have after 5 training runs and 3 follow-up experiments
(v6e #1, #2, #3 — all reverted, all documented below). Subsequent
experiments will be evaluated against v5 BF16 as the baseline.

**Production inference command** (single sample):

```bash
python training/production_infer.py \
    --image P0001201-1.png --mask P0001201-1.png
```

**Batch inference** (writes a JSONL with `{image, mask, prompt, pred}` rows):

```bash
python training/production_infer.py \
    --manifest training/lung_eval_split.jsonl \
    --out-jsonl /tmp/v5_predictions.jsonl
```

`production_infer.py` enforces three things you should NOT override unless
you've read the experiment log and understand what you'd be giving up:

1. **BF16, not FP16.** FP16 GEMM tile-selection adds ~1e-3 noise that's
   the same magnitude as the trained logit gaps on this model. Two
   different processes give different deterministic argmax outputs for
   the same input. We almost concluded the entire training pipeline was
   broken before figuring this out. (See v6c.)
2. **Greedy decoding** (`temperature=0`, `top_p=1`). Any sampling at
   T ≤ 0.5 sharpens logits enough to wash out the small per-image
   visual signal into a global modal answer. (See cross-cutting lesson #1.)
3. **v5 checkpoint by default.** Three v6e attempts have failed to beat
   v5; the architecture / dataset combination has reached a local
   optimum. Don't quietly swap in a "newer" checkpoint without an
   apples-to-apples eval first.

**Production eval command** (full 178-sample holdout, prints per-axis
F1/accuracy):

```bash
python training/evaluate_finetuned.py \
    --model-path checkpoints/dam_lung_pathology_v5/final \
    --eval-manifest training/lung_eval_split.jsonl \
    --temperature 0.0 --top-p 1.0 --dtype bf16 \
    --out-csv training/eval_v5_bf16.csv
```

**Expected v5 BF16 numbers on the 178-sample holdout** (apples-to-apples,
re-measured at v6e3 close-out):

| Axis | v5 BF16 | Notes |
|---|---|---|
| lobe acc | 29.8% | Single-class, 5-way |
| density acc | 34.8% | Single-class, 3-way; below the 46% always-gg baseline |
| morphology acc | 44.4% | Single-class, 2-way; below the 56% always-oval baseline |
| margin F1 | 82.8 | Set-valued, multi-label |
| interface F1 | **67.6** | Set-valued; v5's strongest result |
| adjacent F1 | **81.7** | Set-valued; v5's other strong result |
| bronchial acc | 60.1% | Boolean; below the 72% always-False baseline |
| air_cavity F1 | 0.0 | Both pred and GT mostly say "no cavity" → data floor, not model failure |

**What v5 is good at**: set-valued axes (interface, adjacent, margin) —
adding/removing individual findings. The model can learn presence/absence
of a single feature like spiculation or pleural indentation.

**What v5 is bad at**: single-class multi-way axes (density, morphology,
lobe, bronchial) — picking the SINGLE best class. v5 underperforms the
constant-mode baseline on three of these. This is a real architectural
ceiling, not a tuning issue. Three v6e experiments confirmed it.

**If you need to improve these**: the right next experiment is **v6f —
per-axis classification heads**, which bypasses the LM head and attaches
small linear classifiers on top of mm_projector pooled output for each
axis. This was the originally-planned next step after v6e closed; see
the v6e3 entry below for why it became the recommended path.

### v6f — how to train (implemented)

Code: `training/axis_vocab.py`, `training/axis_heads.py`, `--axis-heads` in
`training/train.py`, eval via `training/evaluate_axis_heads.py`.

```bash
cd simulated_radiologist
CUDA_VISIBLE_DEVICES=0 python training/train.py \
  --model-path checkpoints/dam_lung_pathology_v5/final \
  --manifest ../shenzhen_processed/lung_train_paraphrased.jsonl \
  --images-dir ../shenzhen_processed/images \
  --masks-dir ../shenzhen_processed/masks \
  --output-dir checkpoints/dam_lung_v6f \
  --use-lora --lora-mlp --tune-context-provider \
  --axis-heads --axis-loss-weight 1.0 \
  --weighted-sampler \
  --batch-size 2 --grad-accum 4 --num-epochs 2 --lr 5e-6 \
  --gradient-checkpointing

# Head-only metrics (density/lobe/... without LM generation)
CUDA_VISIBLE_DEVICES=0 python training/evaluate_axis_heads.py \
  --model-path checkpoints/dam_lung_v6f/final \
  --eval-manifest ../shenzhen_processed/lung_eval_split.jsonl \
  --images-dir ../shenzhen_processed/images \
  --masks-dir ../shenzhen_processed/masks \
  --dtype bf16

# Still also run caption-level evaluate_finetuned.py vs v5 BF16 baseline.
```

Heads are saved to `{output_dir}/final/axis_heads.pt` (not part of DAM's
partitioned `save_pretrained`). Warm-start from v5; keep BF16 + greedy for
any LM-side eval.

## TL;DR

* **Recommended config for ~1500 samples:** single-stage Tier B —
  LoRA(r=16, α=32, +MLP) on the LLM, mm_projector trainable,
  context_provider FROZEN, vision_tower FROZEN, LR 1e-4, 4 epochs,
  effective batch 8 (`--batch-size 4 --grad-accum 2`).
* **Trainable params:** ~43 M out of 3.58 B (1.21 %).
  - LoRA on q/k/v/o + gate/up/down ≈ 25 M
  - mm_projector ≈ 18 M
  - All other components frozen.
* **Bugs hit:** 9, all in the integration layer between DAM (written
  for transformers 4.x) and the local environment (transformers 5.0rc0
  + peft 0.18). None in the model forward itself — the loss curve was
  clean from step 1 once the bool / pad_token / config-pop fixes
  landed.
* **Final training result:** 776 optimizer steps in 20.4 minutes,
  train_loss averaged 0.18 (plateaued at ~0.12 from step 50 onward).
  Template fully learned; class imbalance in the data leaks through
  into inference-time defaults.

## Why these training-strategy choices

### Why drop context_provider from the trainable set

My first cut of the script trained `mm_projector + context_provider + LoRA(LLM)`
because the context_provider is the module most directly responsible for
mask-conditioned grounding (the "describe-anything" trick). When I actually
loaded DAM-3B and printed the param counts:

```
[params] total=3584.9M  trainable=454.87M (12.69%)
         · context_provider: 411.47M
         · llm: 25.03M
         · mm_projector: 18.36M
```

411 M trainable params on **1548 samples** = ~265 k params/sample. The
ML rule of thumb is that the safe ratio is ~100 params/sample without
strong regularization; we'd be 2,500× over that. With caption templates
this rigid (5 fields, ~20 distinct skeletons), the model would simply
memorize the template in the first epoch and overfit.

**Fix:** default `--tune-context-provider` to OFF; pass the flag only
when you have several thousand+ samples and want to actually move that
411 M of cross-attention. Tier B for 1548 samples becomes:

```
mm_projector (18 M) + LoRA(25 M) = 43 M trainable  →  28 k params/sample
```

That's still high but in the workable range, especially because LoRA's
low-rank constraint provides extra implicit regularization.

### Why single-stage instead of A→B curriculum

For larger datasets (LLaVA's 558k pretrain → 150k finetune split), a
two-stage curriculum makes sense: pretrain projector on aligned image/text,
then finetune end-to-end on instructions. For 1548 samples and an
already-pretrained DAM, the math goes the other way:

- **No data quantum jump.** Both stages would see the same 1548 samples;
  curriculum value-add is essentially zero.
- **Steps are precious.** 1548 / 8 × 4 epochs = 774 optimizer steps.
  Splitting into 2 epochs of "stage A" (no LLM updates) + 2 epochs of
  "stage B" leaves the LLM with only ~387 update steps — half what it
  could otherwise have.
- **DAM is already pretrained.** projector and context_provider are not
  randomly initialized; they're aligned to the SigLIP features. The
  "warm up the bridge first" justification doesn't apply.

A→B is reserved for the case where we eventually unfreeze
`vision_tower` (which DOES need a stable bridge first) or scale to 5k+
samples with mixed sources.

## Bug diary

The order matters — each fix unblocked the next failure. All bugs were
in the integration layer (DAM ↔ transformers 5.0rc / peft / our
collator), none in the model forward.

### Bug 1 — `Trainer.__init__() got unexpected keyword 'tokenizer'`

**Symptom:** Crash before training starts.

**Root cause:** transformers 5.0 renamed the kwarg from `tokenizer` to
`processing_class`. DAM and most third-party LLaVA forks were written
for 4.x.

**Fix:** Use `inspect.signature(Trainer.__init__).parameters` at runtime
to pick the right kwarg name. The script now works on both 4.x and 5.x.

```python
import inspect
trainer_kwargs = dict(model=model, args=targs, train_dataset=train_set,
                      data_collator=collator)
if "processing_class" in inspect.signature(Trainer.__init__).parameters:
    trainer_kwargs["processing_class"] = tokenizer
else:
    trainer_kwargs["tokenizer"] = tokenizer
trainer = Trainer(**trainer_kwargs)
```

### Bug 2 — `'LlamaForCausalLM' object has no attribute 'pad_token_id'`

**Symptom:** Crash on the first training step inside
`repack_multimodal_data`:

```
File "dam/model/llava_arch.py", line 617, in repack_multimodal_data
    new_inputs_embeds, batch_first=True, padding_value=self.llm.pad_token_id
AttributeError: 'LlamaForCausalLM' object has no attribute 'pad_token_id'
```

**Root cause:** DAM reads `self.llm.pad_token_id` directly. In transformers
4.x, LLaMA exposed `pad_token_id` as a model attribute (mirrored from
config). In 5.x, this mirror was removed — `pad_token_id` lives on
`model.config.pad_token_id` and nowhere else. DAM's training code path
was therefore latently broken under 5.x.

**Fix:** patch the attribute on the model after loading:

```python
if not hasattr(model.llm, "pad_token_id") or model.llm.pad_token_id is None:
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    model.llm.pad_token_id = pad_id
```

This is a runtime monkey-patch rather than an upstream code edit so the
DAM repo stays clean.

### Bug 3 — `repack_multimodal_data` assertion: `new_attention_mask.sum() == attention_mask.sum()`

**Symptom:** Assertion failure on the first training step:

```
File "dam/model/llava_arch.py", line 626, in repack_multimodal_data
    assert new_attention_mask.sum() == attention_mask.sum()
AssertionError
```

**Root cause:** This is the most subtle bug of the lot. Trace:

1. Our collator builds `attention_mask` as `torch.long` (the HF
   convention for the public API).
2. `prepare_inputs_labels_for_multimodal` saves the original via
   `_attention_mask = attention_mask`, internally converts it to
   `bool` with `attention_mask = attention_mask.bool()`, does the
   image-token splicing, and then **casts back** to the original
   dtype on its way out:
   ```python
   attention_mask = attention_mask.to(dtype=_attention_mask.dtype)
   ```
   So the attention_mask returned to llava_llama.forward is `long`.
3. `repack_multimodal_data` then tries to use it as a mask:
   ```python
   inputs_embeds[sorted_idx[i]][attention_mask[sorted_idx[i]]]
   ```
   With a `long`-dtype index, PyTorch interprets this as **advanced row
   indexing**, not boolean masking. A 1-D long tensor `[1,1,1,1,0,0]`
   selects rows `[1,1,1,1,0,0]` — duplicating row 1 four times and row 0
   twice — instead of keeping rows where the mask is True. The token
   count comes out wrong, and the sum-preservation assertion fires.

**Fix:** make the collator emit `attention_mask` as `torch.bool`. The
round-trip through `prepare_inputs_labels_for_multimodal` then preserves
bool semantics, and `repack_multimodal_data` works correctly.

```python
# in collate.py
attention_mask = torch.zeros((len(samples), max_len), dtype=torch.bool)
...
attention_mask[i, :n] = True
```

This is technically inconsistent with HF's "attention_mask is long"
convention, but every piece of code on DAM's training path that
consumes the mask treats it as bool — so the inconsistency was
DAM's, and bool is the correct value to feed in.

### Bug 4 — `LlavaMetaModel.save_pretrained() got unexpected keyword 'safe_serialization'`

**Symptom:** Crash at the first checkpoint save (HF Trainer's
`_save_checkpoint` path):

```
File "transformers/trainer.py", line 4129, in _save
    self.model.save_pretrained(
        output_dir, state_dict=state_dict,
        safe_serialization=self.args.save_safetensors,
    )
TypeError: LlavaMetaModel.save_pretrained() got an unexpected keyword
argument 'safe_serialization'
```

**Root cause:** DAM's `LlavaMetaModel.save_pretrained` is a custom
partitioned saver that only takes `(output_dir, state_dict)`. HF Trainer
in 5.x always passes `safe_serialization`, so the call signature
mismatches.

**Fix:** disable HF Trainer's intermediate saves entirely and do our own
end-of-training save. This was actually the right move for two
independent reasons:

1. HF Trainer would serialize the **full 3.5 GB state_dict** on every
   checkpoint, not just the trainable delta. We have ~43 M trainable
   params; 99 % of that is wasted I/O.
2. For LoRA finetuning we want a separate `lora_adapter/` directory
   that's small and easy to swap, which is not what HF Trainer's save
   produces.

```python
# TrainingArguments
save_strategy="no"
```

End-of-training save is then explicit, with two outputs:
- `final/`: full DAM partitioned checkpoint (~6.8 GB), immediately
  loadable via `DescribeAnythingModel(model_path=...)`.
- `lora_adapter/`: just the LoRA delta + trained mm_projector
  (~166 MB), useful for stacking adapters or sharing.

### Bug 5 — `Object of type SiglipImageProcessor is not JSON serializable`

**Symptom:** Crash in our explicit end-of-training save, after the
component subdirs (`llm/`, `vision_tower/`, etc.) were written but
before the top-level `config.json`:

```
File "transformers/configuration_utils.py", line 950, in to_json_file
    writer.write(self.to_json_string(use_diff=use_diff))
...
TypeError: Object of type SiglipImageProcessor is not JSON serializable
```

**Root cause:** `DescribeAnythingModel.__init__` does:

```python
image_processor = self.model.vision_tower.image_processor
self.model.config.image_processor = image_processor
```

This is convenient at inference time (you can grab the processor off
the config), but it pollutes the config with a non-JSON-serializable
object. When `config.save_pretrained()` later tries to dump the config
to disk, it fails.

**Fix:** pop the attribute, save, restore. Wrap in try/finally so the
attribute is always restored even on save failure.

```python
saved_image_processor = getattr(model.config, "image_processor", None)
if saved_image_processor is not None:
    delattr(model.config, "image_processor")
try:
    model.save_pretrained(save_dir)
finally:
    if saved_image_processor is not None:
        model.config.image_processor = saved_image_processor
```

### Bug 6 — `lora_adapter/` is 5.2 GB instead of ~150 MB

**Symptom:** Save succeeded but the "delta" directory was the size of
the entire LLM. Defeats the whole point of LoRA's "small adapter"
selling point.

**Root cause:** I was originally calling `model.llm.save_pretrained(adapter_dir)`,
expecting peft to override `save_pretrained` to dump only the adapter.
But we used `peft.inject_adapter_in_model(...)`, which patches the LLM
**in-place** by replacing target Linear layers with `LoraLayer`s. The
LLM submodule is still a plain `LlamaForCausalLM`, not a `PeftModel`.
So `save_pretrained` falls through to the default HF save and writes
the entire 5 GB state_dict, base weights and all.

**Fix:** extract LoRA params by name (`"lora_" in k`) and dump them to
a `.pt` file directly. Same for mm_projector. After this fix the
adapter directory is 166 MB — within a factor of 2 of the theoretical
floor of 43 M params × 4 bytes (fp32).

```python
lora_sd = {k: v.detach().cpu()
           for k, v in model.llm.state_dict().items() if "lora_" in k}
torch.save(lora_sd, os.path.join(adapter_dir, "lora_params.pt"))
```

### Bug 7 — tqdm eats the `{loss, grad_norm, ...}` log lines

**Symptom:** 408 KB log file after 100+ training steps, zero
occurrences of the substring "loss". The smoke test had printed loss
fine but that used `logging_steps=1`. At `logging_steps=10` the loss
dict is emitted once per 10 steps via `print()`, but HF Trainer's
default tqdm progress bar refreshes ~once per step with `\r` — so
every loss line is immediately overwritten by the next bar redraw.
When piped to a file, both the loss line AND the carriage-returned
bars land in the file, but the line-oriented tools we used (`grep`,
`tail`) picked up only the tqdm output.

**Fix:** custom `TrainerCallback` that `print(..., flush=True)`s its
own formatted line on `on_log`, plus `disable_tqdm=True` in
`TrainingArguments`. Result is one loss line per `logging_steps`:

```
[train] step=   10  epoch=0.05  loss=2.2782  lr=2.31e-05  grad_norm=2.216
[train] step=   20  epoch=0.10  loss=1.6607  lr=4.87e-05  grad_norm=1.566
```

### Bug 8 — reload fails: `has_tokenizer()` can't find `special_tokens_map.json`

**Symptom:** After a clean training + save, loading the checkpoint via
`DescribeAnythingModel(model_path=...)` crashed with:

```
OSError: Repo id must be in the form 'repo_name' or 'namespace/repo_name':
  '.../final/llm/llm'
```

**Root cause:** Chain of conditions:

1. In transformers 5.0, `tokenizer.save_pretrained()` for LLaMA
   consolidates everything into `tokenizer.json` and
   `tokenizer_config.json`, and **no longer writes the legacy
   `special_tokens_map.json`** (the info now lives inside
   `tokenizer.json`).
2. DAM's `dam/model/language_model/builder.py:has_tokenizer()` gates
   on `os.path.exists(os.path.join(path, "special_tokens_map.json"))`
   — so on reload it returns False even though the tokenizer is
   perfectly fine.
3. `build_llm_and_tokenizer` then falls through to a nested lookup
   at `llm/llm/` which doesn't exist, so HF interprets the path as a
   Hub repo id and blows up with the validation error above.

**Fix:** after `tokenizer.save_pretrained(llm_dir)`, explicitly write
a minimal `special_tokens_map.json` ourselves if it's missing. This
keeps DAM's has_tokenizer check happy without patching upstream code.

```python
stm = {}
for attr in ("bos_token", "eos_token", "unk_token", "pad_token"):
    tok = getattr(tokenizer, attr, None)
    if tok is not None:
        stm[attr] = str(tok)
with open(os.path.join(llm_save_dir, "special_tokens_map.json"), "w") as f:
    json.dump(stm, f, indent=2)
```

### Bug 9 — the CRITICAL one: saved checkpoint generates `karkarkar...`

**Symptom:** After Bug 8 was fixed and the checkpoint reloaded
without errors, inference produced pure gibberish:

```
=== P0001201-1.png ===
MODEL : karkarkarkarkarkarkarkarkarkarkar...
```

The HF weight loader also printed a huge diagnostic:

```
model.layers.{0...31}.self_attn.q_proj.weight                | MISSING
model.layers.{0...31}.self_attn.q_proj.lora_A.default.weight | UNEXPECTED
model.layers.{0...31}.self_attn.q_proj.base_layer.weight     | UNEXPECTED
model.layers.{0...31}.self_attn.q_proj.lora_B.default.weight | UNEXPECTED
```

— and the same for every LLM layer's k_proj / v_proj / o_proj /
gate_proj / up_proj / down_proj.

**Root cause:** `peft.inject_adapter_in_model` works by replacing each
target `nn.Linear` with a `LoraLinear` wrapper whose children are
`base_layer: Linear`, `lora_A: Linear`, and `lora_B: Linear`. After
injection, the model's `state_dict()` therefore contains keys like
`q_proj.base_layer.weight` and `q_proj.lora_A.default.weight`, NOT
the plain `q_proj.weight` that a vanilla `LlamaForCausalLM` expects.

Our `save_pretrained` call dutifully wrote those wrapped keys to disk.
Then DAM's reload path built a plain LLaMA model (no LoRA wrapping),
read the state dict, and found:

- every `q_proj.weight` etc. **missing** → silently randomly initialized
- every `base_layer.weight` / `lora_*.weight` **unexpected** → ignored

The net effect: **every attention + MLP weight in the LLM was
randomly re-initialized at reload time**, turning the 3B LLaMA into a
fresh random model. The only layers that still had their trained
weights were the embedding, layer norms, and `lm_head` — hence the
deterministic `kar` token loop (a single valid token in a random
attention space is the pathological attractor the generator collapses
to).

**Fix:** before saving, merge LoRA deltas into the base weights AND
replace every `LoraLinear` with its (now-merged) `base_layer` so the
state dict keys come back as plain `q_proj.weight`:

```python
from peft.tuners.lora import LoraLayer

targets = [(n, m) for n, m in llm.named_modules() if isinstance(m, LoraLayer)]
for name, module in targets:
    module.merge()                 # fold B @ A * (α/r) into base_layer.weight
    parent_path, _, attr = name.rpartition(".")
    parent = llm.get_submodule(parent_path) if parent_path else llm
    setattr(parent, attr, module.base_layer)  # unwrap
```

This is implemented as `training/merge_lora_into_checkpoint.py`, which
also serves as a standalone recovery tool: given a `lora_adapter/`
directory (`lora_params.pt` + `mm_projector.pt`), it loads base DAM,
injects LoRA, loads the adapter, merges, and writes a clean
partitioned checkpoint. We used this to recover our first training
run without having to retrain.

**Lesson:** always sanity-check a new train → save → reload → infer
pipeline end-to-end on a tiny dataset BEFORE committing to a real run.
The loss curve looked beautiful; the saved checkpoint was structurally
broken.

## What the smoke test produced

After all six fixes, the 8-sample / 2-epoch smoke run printed:

```
[params] total=3584.9M  trainable=43.40M (1.21%)
         · llm: 25.03M
         · mm_projector: 18.36M
{'loss': '2.404', 'grad_norm': '2.557', 'epoch': '0.25'}
{'loss': '2.313', 'grad_norm': '2.453', 'epoch': '0.5'}
{'loss': '1.917', 'grad_norm': '2.161', 'epoch': '0.75'}
{'loss': '1.728', 'grad_norm': '1.667', 'epoch': '1'}
{'loss': '1.551', 'grad_norm': '1.503', 'epoch': '1.25'}
{'loss': '1.305', 'grad_norm': '1.748', 'epoch': '1.5'}
{'loss': '1.402', 'grad_norm': '1.686', 'epoch': '1.75'}
{'loss': '1.673', 'grad_norm': '1.54',  'epoch': '2'}
[save] writing full DAM partitioned checkpoint to /tmp/dam_smoke/final
[save] writing LoRA delta + mm_projector to /tmp/dam_smoke/lora_adapter
  lora params: 25.03M  |  mm_projector: 18.36M
[done]
```

Sanity:

* Loss drops monotonically through epoch 1 (2.40 → 1.30).
* Loss bumps slightly at epoch 2 start (1.40 → 1.67) — expected on a
  tiny 8-sample dataset where the second-epoch examples are seen with
  already-fitted parameters and the gradient signal becomes noisier.
* `grad_norm` stays in the 1.5-2.5 range — healthy, no exploding/vanishing.

## Full 1548-sample run: loss curve and observations

After all 9 bugs were fixed, the full 4-epoch run completed cleanly.

```
[train] step=   10  epoch=0.05  loss=2.2782  lr=2.31e-05  grad_norm=2.216
[train] step=   20  epoch=0.10  loss=1.6607  lr=4.87e-05  grad_norm=1.566
[train] step=   30  epoch=0.16  loss=0.6053  lr=7.44e-05  grad_norm=2.208
[train] step=   40  epoch=0.21  loss=0.2393  lr=1.00e-04  grad_norm=0.631
[train] step=   50  epoch=0.26  loss=0.1661  lr=9.86e-05  grad_norm=0.724
[train] step=  100  epoch=0.52  loss=0.1453  lr=9.19e-05  grad_norm=0.418
[train] step=  200  epoch=1.03  loss=0.1341  lr=7.83e-05  grad_norm=0.239
[train] step=  400  epoch=2.06  loss=0.13xx  lr=5.xx e-05 grad_norm=0.2xx
[train] step=  700  epoch=3.61  loss=0.1190  lr=1.04e-05  grad_norm=0.205
[train] step=  770  epoch=3.97  loss=0.1218  lr=9.50e-07  grad_norm=0.201
{'train_runtime': 1226, 'train_samples_per_second': 5.05,
 'train_steps_per_second': 0.633, 'train_loss': 0.1845, 'epoch': 4}
```

Phase analysis:

| Phase | Steps | Loss | What's happening |
|---|---|---|---|
| Template recognition | 0-30 | 2.28 → 0.61 | Model learns "In the X lobe, there is a Y Z nodule. The margin demonstrates ..." skeleton |
| Template polish      | 30-50 | 0.61 → 0.17 | Skeleton locked; low-variance slots (per-sample verb, connectors) stabilize |
| Slow grind / plateau | 50-776 | 0.17 → 0.12 | Marginal improvement, dominated by memorization of individual samples |

The **plateau at ~0.12 is the effective floor** set by inherent
ambiguity: given a single CT slice + mask, the model can't always
distinguish "well defined" from "well defined + mild spiculation".
Pushing below that on 1548 samples would be memorization, not
learning. This is the precise prediction I made when choosing 4
epochs and LR=1e-4 — the schedule was tuned to let the model reach
the plateau without dwelling on it.

### Inference sanity check (4 training-set samples)

The training data was intentionally chosen here — we're verifying the
pipeline converged on *something*, not measuring generalization.

```
=== P0001201-1 (GT: left lower, part-solid, irregular, no margin features)
MODEL: A ground-glass irregular nodule is present in the right upper lobe.
       The margin demonstrates lobulation. No air bronchogram or cavity
       is present. The nodule-lung interface is well defined, smooth and
       sharp. Adjacent vascular convergence is observed.

=== P002309 (GT: right upper, part-solid, round-to-oval, lobulation,
              well defined + spiculation, vasc conv + pleural indent)
MODEL: The right upper lobe has a ground-glass round-to-oval nodule.
       The margin demonstrates lobulation. No air bronchogram or cavity
       is present. The nodule-lung interface is well defined, smooth and
       sharp. Adjacent vascular convergence is observed.
```

What went right:
* **Template is perfectly learned.** Every output is exactly the
  5-sentence prose skeleton we trained on, in the right order, with
  grammatical agreement (singular vs plural adjacent findings).
* **No residual size artefacts.** The model never emits "X × Y cm",
  matching our deliberate decision to drop size from the captions.
* **No grammar pathologies** (no "is with", no "with X, with Y").

What went wrong — the model's visual grounding is weak:
* It gets the **high-level category** right (nodule exists, in a lung
  lobe, has a margin, has an interface) but gets the **specific
  values** wrong.
* Strong bias toward majority classes:
  - `right upper lobe` is the default guess (525/1548 = 34% of
    training data — the modal class).
  - `lobulation` appears in almost every output (1103/1548 = 71% of
    training data).
  - `well defined, smooth and sharp` is the default interface
    (1234 + 448 appearances).
  - `vascular convergence` appears in almost every "adjacent"
    sentence (1106/1548).

In other words, **the model learned the prior over captions, not the
conditional distribution given the image**. This matches the loss
curve: a constant "predict the mode of each slot" strategy gets
loss ≈ 0.13 because the majority classes account for most of the
per-token CE. The remaining gradient signal (needed to push away from
the mode for a minority-class image) is too weak to escape the
plateau.

### Why this happened and what to try next

Diagnosis: **visual signal is not making it into the LoRA'd
language-model layers in a useful way**. The training loop is
correct; the architectural bottleneck is elsewhere.

Candidate causes, roughly in order of likelihood:

1. **Class imbalance dominates the gradient.** With 71% lobulation,
   the expected gradient for a minority-margin sample is diluted
   by the other 5-6 samples in the batch that all want "lobulation".
   **Fix:** weighted random sampler in the DataLoader. Upsample
   minority combinations (solid + no margin features, ground-glass +
   no adjacent changes, etc.) by the inverse of their frequency.

2. **mm_projector by itself is too small a bridge to re-learn
   mask-region → pathology-vocab mapping.** The LoRA adapters are in
   the LLM, but the LLM only sees what the projector forwards to it;
   if the projector can't change the visual representation enough to
   differentiate two nodule shapes, the LLM has nothing to condition
   on. **Fix:** unfreeze `context_provider` for a short second phase
   (a few hundred steps at LR 2e-5) — this is the "A→B" curriculum
   we discussed earlier, now actually justified because we've
   identified the bottleneck.

3. **focal_crop effective resolution.** If the nodule bounding box
   is <20 pixels before SigLIP's 384×384 resize, the high-frequency
   cues (edge texture, speculation) are averaged out and the model
   literally cannot see the feature you're asking it to describe.
   **Fix:** instrument `dataset.py` to print per-sample bbox sizes
   and compare to the failure modes. If p50(bbox) < 30 px, raise
   `min_box_w/min_box_h` in `dam/describe_anything_model.py` and
   retrain.

4. **Over-regularized LoRA.** r=16 α=32 is conservative. If the
   first three fixes don't move the needle, try r=32 α=64. This
   was my original instinct; I pulled it back to r=16 out of
   overfit fear, but if the model is UNDER-fitting the per-sample
   visual signal, more capacity is the answer.

The experiment discipline should be: **apply fix #1 first** (weighted
sampler is a 10-line change, no architectural risk), retrain, check
if the class-bias symptoms go away. Only move to fix #2 if #1 alone
isn't enough.

## Final config (full 1548-sample run)

```bash
CUDA_VISIBLE_DEVICES=0 python training/train.py \
    --manifest training/lung_train.jsonl \
    --images-dir /home/gyf/yc/lnagent/shenzhen_processed/images \
    --masks-dir  /home/gyf/yc/lnagent/shenzhen_processed/masks \
    --output-dir checkpoints/dam_lung_pathology \
    --use-lora --lora-r 16 --lora-alpha 32 --lora-mlp \
    --batch-size 4 --grad-accum 2 \
    --num-epochs 4 --lr 1e-4 --warmup-ratio 0.05 \
    --gradient-checkpointing \
    --logging-steps 10
```

Effective batch size: 8. Total optimizer steps: 1548 / 8 × 4 ≈ 774.
Warmup steps: 774 × 0.05 ≈ 39. Trainable params: 43 M.

## Known limitations / things to revisit

1. **The DAM `repack_multimodal_data` bug (#3) is upstream.** Our
   workaround is to feed bool from the collator, but the underlying
   issue is that DAM converts bool→long→bool round-trip incorrectly.
   If you ever pass an int attention_mask through any other code path
   that calls `prepare_inputs_labels_for_multimodal` followed by
   `repack_multimodal_data`, you'll hit it again.

2. **LoRA reload path: use `merge_lora_into_checkpoint.py`.** train.py
   now correctly merges before saving `final/`, but if you want to
   start from `lora_adapter/` + a fresh base model (for adapter
   swapping or partial rollback), use the standalone merge script.

3. **The 6.8 G `final/` checkpoint could be slimmed.** It duplicates
   the base vision_tower and context_provider that are unchanged
   from DAM-3B. For sharing/archival, the 166 MB `lora_adapter/` is
   sufficient if the recipient also has nvidia/DAM-3B cached.

4. **No held-out eval in the training loop.** Evaluation is manual:
   run `examples/query_dam_lung_batched.py
   --model-path checkpoints/dam_lung_pathology/final` on a held-out
   slice and diff against the ground-truth manifest. This is where
   the class-bias symptoms will be quantified.

5. **`use_cache=True` warning during training.** HF Trainer prints
   "use_cache=True is incompatible with gradient checkpointing.
   Setting use_cache=False" once at startup. Harmless — we don't
   want KV cache during training anyway — but it's log noise.

6. **Class imbalance is not yet mitigated.** See the
   "Why this happened" section — a weighted random sampler is the
   obvious next step and was intentionally left out of the first run
   so we could measure the baseline degree of bias before treating
   it.

## Experiment log: v2 → v3 → v4 → v5

After the first run (call it **v2** — what the existing sections above
describe), evaluation on the 178-sample holdout exposed total mode collapse
on every categorical axis. The next runs were a structured attempt to
isolate which mechanism was responsible.

### TL;DR of the experiment chain

| Run | What changed vs previous | Train loss plateau | 178-sample greedy eval (key axes) | Vision-ablation agreement (30 samples) | Verdict |
|---|---|---|---|---|---|
| v2 (baseline) | First full run, r=16 +MLP, raw captions | 0.13 | lobe 30%, density 47%, morph 56%, bronchial 0/178 pos | 87.5% (heavy shortcut) | superseded |
| v3 | +5× GPT-4o paraphrase, r=8 attention-only | 0.44 (3.4× higher) | lobe 21% (mode → right lower), density 46%, morph 56%, **interface F1 +13.6 vs ablation**, **adjacent F1 +15.9** | **73.3%** (lobe / bronchial / interface flipped) | backup |
| v4 | + multiplicative weighted sampler (6 axes, clip 8×) | 0.43 | bronchial flipped to 178/178 pos (28% acc), morph mode flipped to irregular, lobe back to right upper | **100%** (regression — sampler killed visual signal) | failed |
| v5 | warm-start from v3, **unfreeze context_provider**, no LoRA, no sampler, lr 5e-6, 2 epochs | 0.443 (≈ v3) | density 34.8%, morph 44.4%, **interface F1 67.6**, **adjacent F1 81.7**, lobe 29.8%, bronchial 60.1% (BF16 numbers) | 100% on most axes under FP16; 0.6% on density / interface under BF16 (the noise-floor discovery) | **PRODUCTION** |
| v6c (no retrain) | Inference precision change FP16 → BF16 on existing v5 checkpoint | n/a (inference-only) | interface F1 54 → **64.6**, adjacent F1 66 → **79.2** on v5; revealed v3-v5 visual signal was real but hidden under fp16 noise | density / interface 99.4% per-image flip rate under BF16 | inference fix folded into production |
| v6e #1 | Random in-batch contrastive loss (`torch.roll(images, 1)`), warm-start v5, lr 1e-5 | aborted at 24% — pos≈neg, contrastive gradient ≈ 0 | (aborted) | n/a | **failed** — random negs too easy on homogeneous corpus |
| v6e #2 | Hard-neg pair sampler (same lobe, different density/morph) + token-restricted labels (mask boilerplate) + contrastive | aborted at 23% — pos_loss descended −24% but neg−pos gap median +0.003 | (aborted) | n/a | **failed** — caption slot-slot leakage; LM can predict slot tokens from prior slot tokens without using image |
| v6e3 | Token-restricted SFT alone (the v6e2 salvage), no contrastive, no hard-neg, lr 5e-6, 1 epoch | 0.156 (−26% from peak) | lobe **−9.6**, density +2.8, morph +5.6, **interface −10.2**, **adjacent −5.9**, bronchial **−7.3** vs v5 BF16 | n/a | **failed** — train_loss reduction didn't translate to holdout; model over-committed to modal slot patterns |

### v3 — paraphrase + small LoRA

**Hypothesis tested:** the model is finding a cheap memorization shortcut on
the rigid 5-sentence skeleton. If we increase the entropy of the text
distribution and shrink the LLM-side adapter capacity, the cheapest descent
direction should become "use the image" instead of "memorize the slot
priors".

**Method**:
1. `training/paraphrase_captions.py` — calls GPT-4o (deepwisdom proxy) to
   produce 4 paraphrases per training caption. Each paraphrase must contain
   every controlled-vocabulary token verbatim (so the eval parser still
   works) but is free to vary sentence order, voice, connectors, and how
   findings are bundled. ~30 normalization rules coerce common GPT
   rewrites ("neither X nor Y" → "no X or Y", "lobulated" → "lobulation",
   etc.) back to canonical phrasing. Final yield: **1249 unique images,
   6245 records, 91% generation success rate**, ~5 min wall time at
   concurrency 16.
2. LoRA shrunk from `r=16, α=32, +MLP` (43M trainable) to
   `r=8, α=16, attention-only` (23.6M trainable).
3. Everything else identical to v2.

**Result**: train_loss plateau **0.44** (vs v2's 0.13). The 3.4× gap is
exactly what we wanted to see — the optimizer can no longer cheap-memorize
the corpus.

**Vision-ablation diagnostic** (30 samples, greedy decoding, image tensor
zeroed for the second pass): per-axis agreement with the real-image pass
fell from **87.5% → 73.3%**. Three axes flipped from "100% identical" to
real grounding:
- **lobe**: 100% → 27% (binary switch — model now picks "right lower" vs
  "right upper" based on whether image is present)
- **bronchial_sign**: 100% → 33%
- **interface**: 67% → 30%

But four axes remained at 100% identical: density, morphology, margin,
adjacent. **Hypothesis confirmed for the broken-shortcut half, but only
partially.**

**Quantitative eval (178 samples, greedy decoding)**: lobe accuracy
*regressed* from 29.8% → 20.8% because v3's binary visual switch flipped
the modal class from "right upper" (matches GT mode) to "right lower" (only
22% of GT). margin / density / morphology unchanged. **adjacent F1 jumped
from 65.8 → 81.7** (real improvement). **interface F1 went 54.4 → 52.6**
(the ablation found a real grounding shift but on the 178-sample greedy
eval the parser couldn't catch it because the canonical-form parsing only
looks for substring presence).

**Important discovery during eval**: `evaluate_finetuned.py` uses
`temperature=0.2 top_p=0.5` by default. With logits divided by 0.2, even a
small per-image visual logit shift (~10%) gets sharpened to ~100% and the
sampling collapses to whichever class is modal *on average across the
whole eval set*. **All v3+ evaluations must use `--temperature 0.0
--top-p 1.0`** (greedy) so per-image argmax shifts survive.

### v4 — multiplicative weighted sampler

**Hypothesis tested**: v3 broke the text-side shortcut but four axes
remained constant because the LABEL distribution (margin 71% lobulation,
adjacent 71% vasc convergence, density 46% gg, bronchial 72% neg) still
makes "predict the mode" a near-optimal Bayesian strategy in expectation.
A strong weighted sampler should change the effective per-batch class
distribution and force the model off the mode.

**Method**:
1. Replaced `LungCaptionDataset.compute_sample_weights` with a
   multiplicative version: `w = ∏_axis 1/freq_axis(class)`, computed per
   *unique image* (not per record — paraphrase expansion would otherwise
   cancel the imbalance signal), then broadcast back to all the image's
   records. Six axes covered (lobe, density, morphology, margin, adjacent,
   bronchial_sign) instead of v2's three (lobe, margin, interface). Max/min
   ratio clipped to 8× via geometric-mean anchor on log scale.
2. Verified weight stats before training: `min=0.25 median=0.72 max=2.03`,
   2280 records below 0.5× weight, 1370 above 2×.
3. Same LoRA + paraphrase as v3, otherwise identical.

**Result**: train_loss plateau ~0.43 (basically unchanged from v3),
**vision-ablation regressed to 100% identical across all 8 axes**.

The 178-sample greedy eval told the story:
- **bronchial_sign flipped from 0/178 positive to 178/178 positive** —
  the sampler successfully made the model stop predicting the negative
  class, but it just over-corrected to the opposite constant.
- **morphology flipped from 100% round-to-oval to 100% irregular** — same
  dynamic, opposite direction.
- **lobe went back to 100% right upper** (the v3 binary switch
  disappeared).
- interface F1 +13.6 (54 → 68) — the one real win.

**Diagnosis**: the sampler manipulates the **marginal distribution
P(label)** but the model needs to learn the **conditional distribution
P(label | image)**. If the per-image visual representation isn't
sufficiently discriminative — i.e., if mm_projector + context_provider
aren't producing image embeddings that DIFFER meaningfully across samples
— then changing P(label) just shifts which constant the model emits.
Sampler is a label-side fix; the bottleneck is on the image side.

**The combined v3 + v4 evidence is sharper than either alone**: paraphrase
breaks text-side memorization, sampler changes the per-batch label prior,
and the model still can't condition on the image. The remaining bottleneck
must be the visual pathway itself: 18M of trainable mm_projector params on
top of a frozen 411M context_provider that has never seen a medical image.
That's the hypothesis v5 tests.

### v5 — unfreeze context_provider (warm-started from v3)

**Hypothesis tested**: the visual pathway capacity is the bottleneck. The
context_provider is the cross-attention module responsible for fusing the
focal-crop features with the full-image features into the token stream
that goes to the LLM. It's pretrained on natural images and dialogue, not
chest CT. 411M frozen params on a domain it has never seen is plausibly
why mm_projector alone (18M params) can't push enough discriminative
signal through to the LLM.

**Method**:
1. **Warm-start from v3** (`--model-path checkpoints/dam_lung_pathology_v3/final`).
   v3 already has the LoRA merged into the base LLM and a partially-trained
   mm_projector. We're not throwing that away — we're refining the visual
   pathway on top of it.
2. **Unfreeze context_provider** (`--tune-context-provider`). 411M params
   become trainable. Total trainable jumps from 23.6M to ~430M.
3. **No LoRA** in v5 — the LLM stays at its v3-merged state. We don't want
   another text-side gradient sink competing with the now-trainable
   context_provider.
4. **LR 5e-6** (vs 1e-4 for v2-v4). Two reasons: (a) 411M params on 1249
   unique images = 330k params/sample, way over the safe ratio, so the
   only thing keeping it from memorizing is a low LR + few epochs;
   (b) context_provider is pretrained — we want a small adjustment, not a
   re-training.
5. **2 epochs** instead of 4. Same logic as the LR — minimize total
   gradient steps on the giant module.
6. No weighted sampler (v4 showed it's harmful when the bottleneck is
   visual).
7. Same paraphrased manifest as v3/v4.

Expected behavior: train_loss should drop from v3's 0.44 plateau if
context_provider unlocks visual signal that mm_projector alone couldn't
project. If train_loss STAYS at 0.44 or rises, that means context_provider
also can't separate these images — and the bottleneck is even further back
(SigLIP vision_tower domain gap on chest CT).

**Result**: train_loss plateau **0.443** — **basically identical to v3's
0.44**. The 411M context_provider, given LR 5e-6 × 2 epochs × ~1500 steps
(grad norm averaged 0.2), produced essentially zero loss improvement.

178-sample greedy eval (key axes vs v3):

| Axis | v3 | v5 |
|---|---|---|
| lobe acc | 20.8% (171/7 right lower/upper) | **26.4%** (129/49 right upper/lower) |
| density acc | 46.1% (100% gg) | **34.8%** (100% part-solid — flipped) |
| morphology acc | 55.6% (100% oval) | **44.4%** (100% irregular — flipped) |
| margin F1 | 82.8% | 82.8% |
| interface F1 | 52.6% | **68.1%** ⭐ |
| adjacent F1 | 81.7% | 81.7% |
| bronchial pos rate | 0/178 | 0/178 |

**Per-sample diff between v3 and v5**: 100% of captions changed,
122/178 lobe predictions changed, 178/178 density and morphology changed.
context_provider unfreezing did affect the model substantially — but the
direction of change was "shift the constant", not "differentiate per-image".

**Full 178-sample vision-ablation** (real-image vs zeroed-image, same
process):

| Axis | % identical | Interpretation |
|---|---|---|
| lobe / density / morph / margin / air_cavity / adjacent | 100% | constant in this process |
| **interface** | **65.2%** | 35% of samples respond to image input ✓ |
| **bronchial_sign** | **65.2%** | 35% of samples flip True/False on image input ✓ |
| Exact full-caption equality | 65% (116/178) | 35% of captions truly image-conditioned |

**The fp16-noise-floor discovery**: while debugging v5's ablation, we
found that **the same model gives different deterministic argmax outputs
across different processes** for the same image at temperature=0.0. This
is fp16 GEMM tile-selection nondeterminism. The eval-script process gave
49/178 "right lower" lobe predictions; the ablation-script process gave
0/30 in its first 30 samples; a third standalone test gave 5/5 "right
lower" everywhere. The signal magnitude on the lobe axis is comparable to
the fp16 noise floor — small visual perturbations and small numerical
perturbations both flip the argmax with similar frequency. **This means
small-N (≤30) ablations can be misleading; always run full-178 ablation
for any subtle effect.**

**Diagnosis**: context_provider unfreezing improved the visual pathway
**a bit** (interface and bronchial_sign axes are now image-conditioned at
~35% per-sample) but not enough to break the dominant per-axis constants.
Combined with the unchanged loss plateau across v3 → v5, this suggests:

1. The mm_projector → context_provider → LLM pipeline is delivering ONLY
   weak per-image discriminative signal — barely strong enough to flip
   logits past the prior on 1/3 of samples, on the 2 simplest binary
   axes.
2. **The bottleneck is now upstream of context_provider** — either the
   SigLIP vision_tower features themselves don't separate chest CT
   nodules well enough at 384×384, or the focal_crop padding washes out
   high-frequency texture, or the medical-image domain shift on a
   natural-image-pretrained vision_tower is the wall.
3. **5e-6 LR was too low** to make a meaningful change to context_provider
   on 2 epochs — but raising it brings overfitting risk on 1249 unique
   images / 411M params. The next experiment needs to either escape the
   plateau with a higher LR or attack a different bottleneck.

### Where this leaves us

After 4 experiments, the failure pattern is clear:

* **Text shortcut** — broken by paraphrase + small LoRA (v3) ✓
* **Per-axis constant collapse on 3/8 axes** — partially broken (lobe /
  bronchial / interface get image-conditioning) ✓
* **Per-axis constant collapse on 5/8 axes** — UNFIXED. density,
  morphology, margin, adjacent, air_cavity all still emit modal answers.
* **Loss plateau at 0.43-0.44** — UNFIXED across v3, v4, v5. The optimizer
  has found a local minimum it can't escape with the configurations we've
  tried.

### What v6 should try

Recommended experiment ladder, in order of estimated ROI:

1. **v6a — higher LR on context_provider only**. Per-param-group LR:
   `1e-4` for mm_projector + LoRA (matching v3), `2e-5` for
   context_provider (4× higher than v5, still 5× lower than the rest).
   The hypothesis is that v5's 5e-6 was just too small to escape the
   plateau, and the warmstart-from-v3 is fine if we give the optimizer
   real momentum. Requires overriding `Trainer.create_optimizer`.

2. **v6b — unfreeze vision_tower**. SigLIP at LR 1e-6, very small. Test
   whether the medical domain gap is the wall. High overfitting risk —
   train for at most 1 epoch and use eval-checkpoint to track when
   per-axis F1 starts dropping.

3. **v6c — drop greedy, use BF16 inference**. Even if visual signal is
   weak, doing inference in BF16 instead of FP16 reduces noise floor 8×
   and lets the existing signal differentiate more samples. Cheap to
   try (one config flag) and may improve current checkpoints
   immediately.

4. **v6d — focal_crop bbox bump**. `min_box_w/h` from 48 → 64 — rescues
   the bottom 10% of samples whose nodule short-side is <30 px and
   whose effective resolution after focal_crop+resize is ≤45 px. Won't
   fix the dominant failure but is a free 5-10% accuracy bump on the
   long tail.

5. **v6e — contrastive auxiliary loss**. For each batch, add a term that
   penalizes assigning the same caption to image A and a randomly
   chosen image B. This directly attacks the "ignore image" failure
   mode but requires modifying the loss path. Save for last.

The cheapest informative experiment is v6c (BF16 inference) — it doesn't
need retraining and tells us how much of the weak-signal symptom is
inference numerics vs actual model capacity. Run it on v3, v4, v5 in
parallel to see whether ANY existing checkpoint becomes usable when
inference precision is fixed.

### v6c — BF16 inference

**Hypothesis tested**: the v3-v5 visual signal is comparable in magnitude
to fp16's GEMM-tile-selection numerical noise. Casting model and image
pipeline to bf16 (which has 8× lower mantissa noise than fp16 in the
relevant range and is deterministic across processes for the same input)
should reveal whatever visual grounding the trained models actually have.

**Method**: added `--dtype bf16` flag to both `evaluate_finetuned.py` and
`vision_ablation.py`. After loading the DAM checkpoint (which casts
everything to fp16 internally), explicitly cast the whole model + each
sub-component (vision_tower, mm_projector, context_provider) to bf16, and
monkey-patch `dam.get_image_tensor` to emit bf16 tensors. No retraining.

**Result on the 178-sample full ablation** (real image vs zeroed image,
% identical predictions, BF16 inference):

| Axis | v2 baseline | v3 | **v5** |
|---|---|---|---|
| lobe | 100% | 100% | 100% |
| density | 91% | 100% | **0.6%** ⭐⭐⭐ |
| morphology | 91% | 100% | 100% |
| margin | 100% | 100% | 100% |
| air_cavity | 100% | 100% | 100% |
| interface | 46% | 39% | **0.6%** ⭐⭐⭐ |
| adjacent | 46% | 100% | **17.4%** ⭐⭐ |
| bronchial_sign | 100% | 39% | 100% |
| **Full caption equality** | 82/178 (46%) | 69/178 (39%) | **1/178 (1%)** |

**v5 in BF16 has dramatic per-image visual conditioning**: 99.4% of
density predictions, 99.4% of interface predictions, and 82.6% of
adjacent predictions actually change when the image is zeroed. Only 1
caption out of 178 is identical between real and zeroed image. That's
the strongest visual grounding we've ever measured.

**This rewrites the entire v3 → v5 narrative**: the FP16 ablation said
v5 had 100% mode collapse on every axis. The BF16 ablation says v5 has
near-total per-image conditioning on three of those eight axes. The
v3 → v5 progression that looked dead was actually the model genuinely
learning to use the visual stream, but the trained signal was below the
fp16 numerical noise floor, so we couldn't see it. **`disable_torch_init`
+ implicit fp16 cast at load time was washing out everything we trained.**

### …But the per-image conditioning is anti-correlated with truth

After confirming v5+bf16 has strong per-image variation, we computed
confusion matrices on the 178 holdout to see whether the variation is
correctly classifying individual images. The result is sobering:

**Density (v5 bf16, 178 samples)**:

| GT \ Pred  | ground-glass | part-solid | solid |
|---|---|---|---|
| ground-glass (82) | 23 | 59 | 0 |
| part-solid (62)   | 14 | 48 | 0 |
| solid (34)        |  8 | 26 | 0 |

- gg recall: 28% (below uniform-random baseline of 33%)
- part-solid recall: 77%
- solid recall: 0% (never predicted at all)
- **always-gg baseline: 46%; v5 actual: 39.9%** — worse than the constant
  prior

**Morphology (v5 bf16)**: irregular recall 76%, round-to-oval recall 26%,
**always-round-to-oval baseline 56%; v5 actual 48.3%** — also worse than
the constant prior.

**Bronchial sign**: TP=16, FP=37, FN=34, TN=91. P=0.30, R=0.32, F1=0.31.
Accuracy 0.60. **Always-False baseline: 0.72** — the per-image variation
hurt accuracy on this axis. The 53/178 predicted-positive rate matching
GT 50/178 was a coincidence of marginals; the per-sample correlation is
near zero.

**The new diagnosis**: the model HAS learned to extract per-image visual
features and produce per-image-distinct outputs (density flips on 99.4%
of samples!). But the visual features it has learned to use are
**anti-correlated with the labels we want**. Specifically, the model
learned "if the image patch has texture X, predict part-solid" — but
texture X is correlated with overall image brightness or noise level
rather than nodule density.

This is a fundamentally different failure mode than "the model ignores
the image":

| Old diagnosis (FP16-based) | New diagnosis (BF16-confirmed) |
|---|---|
| Model ignores the image | Model uses the image but extracts wrong features |
| Fix: increase visual signal magnitude | Fix: align extracted features with target labels |
| Try: unfreeze context_provider, larger LoRA, contrastive | Try: per-axis classification heads, label-aware loss, smarter feature extraction |

**Why the wrong features?** Most likely candidates:
1. **Label noise / definitional ambiguity**. Density is annotated by
   radiologists; the gg/part-solid boundary is genuinely fuzzy and
   subjective, especially on small nodules. If the noise floor in the
   labels is ~25%, no amount of visual training can push accuracy above
   ~75% on this axis.
2. **Visual confound**. The model might be picking up image-acquisition
   artifacts (slice thickness, reconstruction kernel, window/level)
   that vary across patients and correlate with study site rather than
   nodule density. If different sites have different mode densities,
   the model learns site→density rather than image-content→density.
3. **Insufficient representational separation in mm_projector**. Even if
   SigLIP encodes nodule density, the 18M-param mm_projector + frozen-
   then-unfrozen 411M context_provider might be projecting it into a
   subspace where the LLM can't read it cleanly. The output is sensitive
   to the input but in a confused mapping.

**Cross-checking against eval accuracy on the previously-impressive
axes**: interface F1 went 54.4 → 64.6 from v2 fp16 → v5 bf16. That's a
real improvement and the only one. Adjacent F1 went 65.8 → 79.2 from v2
fp16 → v5 bf16. Both of these are set-valued axes where the model learns
to add or remove a finding — and both moved in the right direction. The
single-class-per-sample axes (density, morphology, lobe, bronchial) all
got worse or stayed flat.

**This pattern is informative**: set-valued additions/deletions can be
learned even when the absolute single-best class can't. The model
*doesn't* know "this nodule is part-solid", but it CAN learn "this
nodule has spiculation" because spiculation is a presence/absence
question on a single visual feature, not a multi-class classification.

### Cross-cutting lessons (continued)

Lessons 7-12 from the v6c → v6e3 chain have been consolidated into the
main "Cross-cutting lessons" list at the bottom of this document. Look
there for the canonical numbered list.

### What this means for v6a / v6b / v6d / v6e

v6a (per-param-group LR) and v6b (unfreeze vision_tower) were both
designed to fix "the visual signal is too weak". v6c proved the visual
signal is fine — it's the feature-to-label mapping that's broken.
Recommended revisions:

- **v6a is now low-priority**: more LR on context_provider would just
  let it learn the wrong features faster. Skip unless we have a reason
  to believe gradient is the bottleneck.
- **v6b is interesting but risky**: unfreezing vision_tower could let
  the model learn medical-domain features correctly — but only if
  paired with a loss that punishes wrong features. Without that, it'll
  amplify the same problem.
- **v6d (focal_crop bbox bump from 48→64)**: still cheap, still good
  for the long tail. Do it.
- **v6e (contrastive auxiliary loss)**: now the most important
  experiment. The contrastive loss "image A's caption shouldn't fit
  image B" directly targets the feature-to-label alignment problem.
  This is now the recommended next major experiment.

A new candidate emerged from v6c:

- **v6f — explicit per-axis classification heads**. Add small linear
  heads on top of the pooled mm_projector output that predict density,
  morphology, lobe, etc. directly via cross-entropy. Train them jointly
  with the LM loss. This gives the model a direct supervised signal
  on what visual features should map to what labels, instead of
  hoping the LM-only loss implicitly learns it. ~2 hours of code.

### v6e attempt #1 — random in-batch contrastive (FAILED)

**Hypothesis tested**: v6c showed v5 already produces per-image-distinct outputs
in BF16, but the per-image features are anti-correlated with the labels we
want. A contrastive loss that says "caption_i should fit image_i better than
image_{i-1}" should directly punish the wrong-feature failure mode.

**Method**:
1. Added `ContrastiveTrainer.compute_loss` in `train.py`. For each batch, do
   the normal positive forward, then a second forward with `images` rolled by
   1 along the batch dim ("each sample sees the previous sample's image").
   Hinge: `total = pos_loss + 0.5 * max(0, 0.5 - (neg_loss - pos_loss))`.
2. Warm-start from `v5/final`, `--tune-context-provider`, no LoRA.
3. lr 1e-5, 2 epochs, paraphrased manifest.

**Smoke test (8 samples, 2 epochs)** confirmed pipeline integrity AND
delivered the first datapoint of the diagnosis: at step 1, `pos=0.148
neg=0.147` — i.e. the v5 checkpoint gives essentially the same LM loss
whether you give it the right or the wrong image. v6c's anti-correlation
diagnosis became a numerical certainty.

**Full run aborted at step 370 / ~24% in**. 250+ logged steps showed:

| Metric | Value |
|---|---|
| `pos − neg` gap, max abs over 250 steps | ±0.014 |
| `pos − neg` gap, median | ~0.002 |
| margin term | 0.485-0.508 (a 0.023 noise band) |
| total loss | 0.65-0.72, no trend |
| grad_norm | 0.16-0.27 (healthy but mostly LM-driven) |

The contrastive gradient was being applied but contributed effectively zero
movement. Two structural reasons:

1. **Random in-batch negatives are too easy on a homogeneous dataset.** All
   6245 records are 5-sentence radiology captions with the same skeleton.
   A randomly chosen negative caption shares ~70% of its tokens with the
   positive (both contain "The margin demonstrates...", "The nodule-lung
   interface is..."), so on the LM loss scale the wrong-image pairing
   barely registers.

2. **Boilerplate tokens dilute the discriminative signal.** Of ~60 tokens
   per caption, only ~5-6 actually depend on the image (lobe name, density
   word, morphology word, margin descriptor, adjacent finding). The mean-
   reduced CE that the model returns averages those 5 tokens against 55
   image-independent ones, so any per-image difference on the discriminative
   tokens gets divided by ~12 before reaching the contrastive term.

3. **Algebraic confirmation**: with `total = pos + 0.5 * max(0, 0.5 - (neg-pos))`
   and `neg ≈ pos`, the parameter gradient is `1.5*∇pos − 0.5*∇neg`.
   When the model can't tell pos from neg, ∇pos ≈ ∇neg, so the contrastive
   contribution to the gradient is `0.5*(∇pos − ∇neg) ≈ 0`. The LM
   gradient drives the optimizer; the contrastive term is a no-op.

**Lesson**: pos ≈ neg at step 1 is not a starting condition the contrastive
loss can recover from on its own — you need either harder negatives (so
they actually disagree at the start) or a token-restricted loss (so the
5 discriminative tokens drive the per-batch loss instead of being averaged
out).

**Next: v6e attempt #2** combines both fixes — pair anchor with hard
negative (same lobe, different density/morphology) and restrict the LM
labels to discriminative slot tokens only.

### v6e attempt #2 — hard negatives + token-restricted labels (FAILED)

**Hypothesis tested**: attempt #1 failed because (a) random in-batch negatives
on a homogeneous corpus produce neg ≈ pos at the LM-loss level, and (b) the
~5-10 image-dependent tokens per caption are diluted by ~50 boilerplate
tokens in the mean-reduced CE. Fixing both should make the contrastive
gradient meaningful.

**Method**:
1. **HardNegativePairBatchSampler** in `dataset.py`: pre-compute (lobe,
   density, morph) for each record, then for each anchor select a hard
   negative from records with the SAME lobe and DIFFERENT density/morph.
   Yields batches as `[a1, n1, a2, n2, ...]` so adjacent positions form a
   pair. Coverage on the paraphrased manifest: **6234 / 6245 records have a
   true hard negative** (99.8%); 11 fall back to random.
2. **Token-restricted labels** in `collate.py`: tokenize a fixed list of 25
   discriminative slot phrases (lobe names, density words, morphology,
   margin descriptors, interface words, adjacent findings, bronchial sign,
   air bronchogram, cavity), do greedy subsequence search over each
   caption's response tokens, mask everything ELSE to IGNORE_INDEX. The
   model's CrossEntropyLoss then averages over only the slot tokens
   (~30/65 ≈ 46% of response tokens on a typical caption — higher than the
   conservative "5-10" estimate because each slot phrase tokenizes to
   multiple subwords).
3. **ContrastiveTrainer.compute_loss** uses swap-within-pair permutation
   `[1,0,3,2,...]` instead of `torch.roll(images, 1)` so each anchor sees
   its hard negative's image.
4. Same warm-start, freezing, LR, epochs as attempt #1.

**Smoke test (8 samples)** showed pos_loss decreasing 0.20 → 0.06 over 16
steps (real slot-token learning) and grad_norm 0.5-0.9 vs attempt #1's
0.16-0.27 — token restriction concentrated the signal **3-5×** as
designed. Pipeline integrity confirmed.

**Full run aborted at step 360 / ~23% in**. Statistics over steps 180-360:

| Metric | Value |
|---|---|
| `neg − pos` gap, mean over 180 steps | **+0.003 nat/token** |
| `neg − pos` gap, max positive | +0.010 |
| `neg − pos` gap, max negative | **−0.022** (step 360, model preferred wrong image) |
| margin term range | 0.490-0.522 (band of 0.032) |
| pos_loss trajectory | 0.21 → 0.16 (−24%, real slot-token SFT progress) |
| total loss | 0.466 → 0.413 (−11%) |
| grad_norm | 0.4-1.4 (3-5× attempt #1) |

**Diagnosis**: SFT-on-slot-tokens is genuinely working (pos_loss descent and
gradient magnitude both confirm it), but the pos vs neg gap is statistically
indistinguishable from zero. The model is learning to predict slot tokens
from **prior caption tokens**, not from the image. Concretely:

- Conditional on the prefix `"In the right upper lobe, there is a part-solid"`,
  the LM can give `"round-to-oval"` a perfectly reasonable probability based
  on dataset-level slot-slot correlations alone.
- Paraphrase augmentation does NOT break this because every paraphrase of the
  same image preserves the slot values verbatim — the prior context still
  leaks the answer.
- When ∇_pos ≈ ∇_neg (because the model isn't using the image to predict
  the next slot token), the contrastive gradient `−w · (∇neg − ∇pos)` is
  zero **regardless of the contrastive weight w**. Cranking weight up
  doesn't help — the gradient direction is wrong, not the magnitude.

**Why this is a different failure than attempt #1**:

| Aspect | Attempt #1 | Attempt #2 |
|---|---|---|
| pos_loss descent | flat | **−24%** ✓ |
| grad_norm | 0.16-0.27 | **0.4-1.4** ✓ |
| mean (neg − pos) gap | ~0 | **+0.003** (tiny but measurable) |
| Failure mechanism | LM gradient signal too weak | **Caption slot-slot correlation leaks the answer** |

**Lesson #10** (added to cross-cutting lessons): contrastive image/caption
losses on autoregressive LM heads are vulnerable to **same-caption slot
leakage** — if any token in the caption can statistically predict any other,
the model can lower neg_loss without ever using the image. Fixing this
requires either: (a) masking prior slot tokens from input_ids during the
contrastive forward, or (b) abandoning the LM head entirely and adding
per-axis classification heads on the pooled visual representation (the
v6f experiment we originally planned).

**v6e is now considered closed**. The right next experiment is **v6f —
per-axis classification heads** — which attaches small linear layers on top
of mm_projector pooled output and trains them with CE directly. This
bypasses the LM entirely on the slot prediction task and removes the
caption slot-slot leakage path.

**Salvage opportunity**: token-restricted SFT (without contrastive) is a
real free win. The pos_loss descent on slot tokens proves the model can
learn them more efficiently when the boilerplate is masked. Worth a
follow-up "v6e3" run with `--token-restricted-labels` ALONE (no
`--hard-negatives`, no `--contrastive-weight`) to measure whether the
slot-token-only SFT improves single-axis accuracy on its own.

### v6e3 — token-restricted SFT alone (FAILED — the salvage was a mirage)

**Hypothesis tested**: v6e attempt #2 measured a 24% reduction in pos_loss on
slot tokens when boilerplate was masked out of the LM labels. With the
contrastive forward removed (which we proved did nothing), running the same
token-restricted SFT alone should be a free improvement on slot-token
prediction quality without the architectural complexity of contrastive.

**Method**:
1. Re-added ONLY `--token-restricted-labels` to `train.py` / `collate.py`.
   Removed all contrastive / hard-negative code paths from the previous
   revert.
2. Conservative config: warm-start v5, `--tune-context-provider`, no LoRA,
   single forward, lr 5e-6, 1 epoch, effective batch 8, no weighted sampler.

**Smoke test (8 samples, 4 epochs)**: loss 0.133 → 0.089 (−32%); save
pipeline clean. 1.84 step/s (single forward, 2x faster than v6e2's double).

**Full training**: 780 steps / 1 epoch / 22.6 minutes. Loss trajectory:
0.205 (warmup peak) → **0.156** (min at step 760). −26% reduction. The SFT
descent was real and clean, exactly matching the v6e2 attempt #2 prediction.
grad_norm stayed 0.5-1.7 throughout — healthy active learning.

**Holdout eval (178 samples, BF16, greedy, apples-to-apples vs v5 BF16
re-run in the same process to control for fp16/bf16 nondeterminism)**:

| Axis | v5 BF16 | v6e3 BF16 | Δ |
|---|---|---|---|
| lobe acc | **29.8%** | 20.2% | **−9.6** |
| density acc | 34.8% | **37.6%** | +2.8 |
| morphology acc | 44.4% | **50.0%** | **+5.6** |
| margin F1 | **82.8** | 82.4 | −0.4 |
| interface F1 | **67.6** | 57.4 | **−10.2** |
| adjacent F1 | **81.7** | 75.8 | **−5.9** |
| bronchial acc | **60.1%** | 52.8% | **−7.3** |
| air_cavity F1 | 0 | 0 | tied (data floor) |

**Net**: 2 small wins (density +3, morph +6) at the cost of 4 large
regressions (lobe −10, interface −10, adjacent −6, bronchial −7). v6e3 is
unambiguously WORSE than v5 on the holdout.

**Most painful regression**: interface F1 −10.2. Interface descriptors
("well defined", "smooth", "sharp", "spiculation") ARE in
DISCRIMINATIVE_PHRASES, so the focused training "should" have helped this
axis specifically. Looking at the precision/recall split:
- v5: P=63.0  R=72.9  F1=67.6
- v6e3: P=51.4  R=65.0  F1=57.4

Both P AND R drop. It is not a precision-recall tradeoff; the model's
predictions just got worse on the same axis we focused training on.

**Diagnosis** — what we missed in the v6e2 #2 SFT-descent celebration:

1. **Lower training loss on slot tokens ≠ better label prediction.** What
   the slot-token CE actually rewards is "fit your slot prediction to the
   training distribution of slot transitions", not "extract the correct
   slot from the image". Since paraphrase preserves slot values verbatim
   and the dataset has cross-slot statistical correlations (right-upper
   nodules tend to be round-to-oval, etc.), the model can lower training
   loss by sharpening its predictions toward modal slot patterns — which
   is what overfit-on-prior-distribution looks like.
2. **Boilerplate contributes context constraints we can't see.** When the
   model has to predict "the margin demonstrates" before "lobulation" it
   was implicitly using the surrounding sentence structure to constrain
   the slot choice. Mask out the boilerplate and that constraint vanishes
   — the model learns to predict slot tokens "in vacuum", and at inference
   time it loses the language-modeling scaffold that helped pick the right
   one.
3. **The lobe regression confirms this**. The lobe phrase appears at the
   start of the response ("In the X lobe, ..."). With token-restricted
   labels, the model only learns "predict lobe-name token at position
   2-5" without learning the surrounding sentence shape. At inference,
   without the language-modeling pressure to write a coherent opening, it
   commits to whichever lobe its damaged-context-provider thinks is most
   likely, which is the modal class.

**Cross-cutting lesson #11**: training loss reduction on a restricted
sub-objective is not evidence that the sub-objective is the right one.
Always pair "loss went down" with "evaluation metric went up" before
declaring a win. We celebrated v6e2 attempt #2's pos_loss descent without
checking whether the descent was happening for the right reason. v6e3
proved it wasn't.

**Decision**: revert the token-restricted code, delete the v6e3
checkpoint, and **stop running training experiments**. Three v6e attempts
across two different mechanisms (contrastive #1, contrastive+restriction
#2, restriction-alone #3) all regress relative to v5. This is a strong
signal that:
- v5 is at or very near a local optimum given the current architecture
  and dataset.
- Further wins require either: (a) breaking the LM-head bottleneck with
  per-axis classification heads (the originally-planned **v6f**), OR
  (b) attacking the data side (more / better / less correlated training
  examples). Both are larger projects that should be planned, not iterated
  blindly.

**Production stance** (post-v6e3): **v5 + BF16 inference remains the
production checkpoint**, indefinitely. The next work track is production
hardening (canonical inference script, eval coverage, regression tests),
not training experiments.

### Best checkpoint summary

| Checkpoint | When to use it |
|---|---|
| **v5 + BF16 inference** | The strongest checkpoint on set-valued axes (interface F1 67.6, adjacent F1 81.7). Use this for any practical inference today — `production_infer.py` defaults to it. |
| v3 + BF16 | Backup if v5 misbehaves on the set-valued axes (it is sometimes more conservative). |
| v2, v4, anything FP16 | **Avoid.** v2/v4 are superseded by v5; FP16 inference washes out the trained signal regardless of checkpoint. |
| v6e1, v6e2, v6e3 | **Never use.** All three regress against v5 BF16 on the holdout. v6e1/v6e2 checkpoints were not even saved (training aborted mid-run); v6e3's checkpoint was deleted at close-out. The eval CSV `eval_v6e3_bf16.csv` is preserved as evidence of the regression. See the v6e1/2/3 entries below for the diagnoses. |
| any future v6f+ | Pending. v6f (per-axis classification heads) is the recommended next experiment per cross-cutting lesson #12. |

### Cross-cutting lessons

These are claims I'm now confident in after the v2 → v4 chain:

1. **Greedy decoding at eval time is non-negotiable for early models.**
   Sampling temperature ≤ 0.5 sharpens logits enough that small visual
   signals are washed out into a global modal answer. Any "the model is
   collapsing" diagnosis from sampling-based eval must be re-checked under
   greedy first. We almost mis-attributed v3's lobe behavior to "still
   broken" because the temperature=0.2 eval said 100% mode.

2. **Vision-ablation is the single most informative diagnostic.** It cost
   10 minutes to write and 2 minutes to run, and it disambiguated four
   plausible failure modes (resolution / class imbalance / shortcut /
   architectural). It should be run after every checkpoint, not just when
   things look bad.

3. **Caption diversification raises the entropy bar but does NOT change
   the label distribution.** Five paraphrases of "the margin demonstrates
   lobulation" still teach the model "lobulation" 100% of the time on
   minority samples. Paraphrase fixes text-skeleton memorization; it does
   nothing for label-class memorization.

4. **Weighted sampling has a sharp downside when visual capacity is the
   bottleneck.** Without enough image-conditional signal, oversampling
   minority classes just teaches the model "the marginal is more uniform
   than I thought" — it picks a different constant, not a per-image
   answer. Sampler is the right tool only AFTER you've confirmed the
   image-conditional pathway is working (e.g., via vision-ablation showing
   <50% real-vs-zero agreement on some axis).

5. **`min_box_w/h=48` clamps activate on 83% of our samples** (median bbox
   short side = 28 px). The focal-crop pipeline is healthy at the median
   (~75 px nodule after 384 resize) but the bottom 10% gets only ~45 px.
   This is not the dominant failure mode but it's a free 10% rescue if
   raised to 64 in a future run.

6. **The `WARNING:root:Caution: Your LLM is currently in training mode...`
   noise is from `freezed_module_patch`** running every step. It's
   harmless. Suppress with `logging.getLogger().setLevel(logging.ERROR)`
   in train.py — `run_ws.log` is 95% this warning.

The next set of lessons came from the v6c → v6e chain. They are framed
around what we discovered when *trying to push past v5* and finding
that the obvious knobs (more contrastive, harder negatives, focused
loss) all failed.

7. **Always run inference in BF16, not FP16**, when the model has weak
   visual signal. FP16 GEMM tile selection introduces ~1e-3 magnitude
   nondeterminism that can flip argmax on any axis where the trained
   logit gap is small. Different processes give different deterministic
   answers. We almost concluded our entire training pipeline was broken
   when in fact it had real signal hidden by inference numerics. (v6c)

8. **Per-image variation in ablation ≠ per-image accuracy.** Vision
   ablation tells you whether the model distinguishes between image
   inputs. It does NOT tell you whether those distinctions match the
   labels. Always pair ablation (sensitivity) with confusion matrices
   (specificity / correctness). v6c showed v5 had 99.4% per-image
   variation on density but the variation was anti-correlated with
   the GT label. (v6c)

9. **Set-valued axes are more learnable than single-class axes** with
   our current pipeline. Adding "spiculation" or "pleural indentation"
   to a caption is a single bit per feature; choosing one of three
   density classes is a 3-way classification with class-imbalance and
   label-ambiguity headwinds. The eval should weight these differently
   when judging progress. (v6c)

10. **Contrastive image/caption losses on autoregressive LM heads are
    vulnerable to same-caption slot leakage.** If any token in the
    caption can statistically predict any other (which is true for the
    lung dataset because lobe-density-morph have non-trivial joint
    distributions), the model can lower neg_loss without ever using
    the image. Algebraically: when ∇pos ≈ ∇neg, the contrastive
    gradient `-w · (∇neg - ∇pos)` is zero **regardless of the weight
    `w`**. Cranking the contrastive coefficient up doesn't help — the
    gradient direction is wrong, not the magnitude. Fixing this
    requires either masking prior slot tokens from input_ids during the
    contrastive forward, or abandoning the LM head entirely (per-axis
    classification heads on the pooled visual representation).
    (v6e attempt #2)

11. **Training loss reduction on a restricted sub-objective is not
    evidence that the sub-objective is the right one.** Always pair
    "train loss went down" with "evaluation metric went up" before
    declaring a win. v6e attempt #2 measured a 24% reduction in
    pos_loss when boilerplate was masked from CE; we celebrated. v6e3
    re-ran the same restricted SFT on its own and confirmed the
    descent was real, but the holdout regressed across 4 of 8 axes
    because lower CE on slot tokens reflected "more confident
    prediction of training-distribution slot transitions", not
    "better extraction of slot values from the image". The model
    over-committed to modal slot patterns and lost the
    language-modeling scaffold that helped pick the right one at
    inference time. (v6e3)

12. **When three different attempts on the same architectural axis all
    regress, the architecture has reached a local optimum on this
    dataset — stop iterating in the same loss-shaping direction and
    plan a structural change instead.** v6e #1 (random contrastive),
    v6e #2 (hard-neg + token-restricted contrastive), v6e #3
    (token-restricted SFT alone) all failed to beat v5 on holdout. Each
    attacked the same bottleneck (LM-head reading visual features
    through context_provider) with a different loss-side knob. None
    moved the single-class axes above the constant-mode baseline. The
    next experiment is not "another contrastive variant" — it is
    **v6f**, per-axis classification heads that physically bypass the
    LM head's caption-internal slot leakage path. The lesson: keep a
    rolling count of failed attempts on a single bottleneck; at 3, the
    next attempt should be a different *kind* of change, not another
    knob on the same loss. (v6e1/2/3 close-out)

## File map

| File | Role |
|---|---|
| `train.py` | Entry point. Loads DAM, configures freezing, optionally injects LoRA, runs HF Trainer, saves `final/` and `lora_adapter/`. |
| `dataset.py` | `LungCaptionDataset`. Reads JSONL manifest, calls `dam.get_image_tensor()` so preprocessing is bit-exact with inference. |
| `collate.py` | `DAMCollator`. Builds `input_ids` / `labels` / `attention_mask` (bool!) / `images`, masks the prefix so loss is computed only on the assistant response. |
| `build_lung_manifest_from_gt.py` | Dataset-specific: parses `tabular_info_eng.xlsx`, normalizes fields, renders structured-prose captions, writes JSONL manifest. |
| `split_manifest.py` | Splits a manifest into train/eval. |
| `merge_lora_into_checkpoint.py` | Recovery / adapter-swap tool. Given a `lora_adapter/` directory, rebuilds a clean merged DAM checkpoint on top of base DAM-3B. Also serves as the reference implementation for the in-process merge that `train.py` now does. |
| `lung_train.jsonl` | Generated manifest (1548 records, no size, no Chinese). |
| `lung_train_split.jsonl` / `lung_eval_split.jsonl` | 1370/178 train/eval split. |
| `lung_train_paraphrased.jsonl` | 6245-record manifest, 5× paraphrase via GPT-4o (1249 unique images × 5 captions each). Used by v3+. |
| `paraphrase_captions.py` | Threaded GPT-4o paraphrase pipeline with normalization rules + verbatim-token validation. |
| `vision_ablation.py` | Diagnostic: re-runs inference with image tensor zeroed and reports per-axis agreement with the real-image pass. The most useful tool we built. |
| `evaluate_finetuned.py` | Structured 178-sample eval. **Always run with `--temperature 0.0 --top-p 1.0 --dtype bf16`** for v3+ checkpoints. |
| `production_infer.py` | **Canonical production inference entry point.** Hard-codes BF16 + greedy + v5 default. Use this — never call DAM directly from production code. |
| `eval_v5_bf16.csv` | The current production-baseline 178-sample eval dump. **This is the file new experiments should diff against.** |
| `eval_v6e3_bf16.csv` | Preserved as evidence of the failed token-restricted-SFT experiment (v6e3). Useful when reading the v6e3 entry below to see the actual per-sample regressions. |
| `TRAINING_NOTES.md` | This file. |
