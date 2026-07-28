"""Finetune DAM on a (image, mask, caption) dataset.

Architecture recap (so the freezing flags below make sense):

    LlavaLlamaModel
    ├── vision_tower         SigLIP, takes [B, 4, H, W] (RGB + 1-ch mask)
    ├── context_provider     cross-attn that fuses full-image + focal-crop
    │                        features. The "describe-anything" trick.
    ├── mm_projector         small MLP: vision dim → llm hidden size
    └── llm                  LLaMA-style causal LM

The model already supports per-component "tune_*" flags via
freezed_module_patch() in dam/model/llava_arch.py — we just have to set them
on `model.config` AND set requires_grad on the corresponding parameters.

Default tier (Tier A): mm_projector + context_provider trainable, everything
else frozen. This is the safest default for a small medical dataset:
    * Vision tower stays frozen → no risk of corrupting SigLIP features
    * LLM stays frozen → no catastrophic forgetting on language
    * The two trained pieces are exactly the modules that decide HOW the
      masked region is fused into the LLM context, which is the part of the
      model most directly tied to "describe what's inside the mask".

Tier B (--use-lora): Tier A + LoRA adapters on the LLM's attention projections.
Use this when you have a few thousand+ samples and want the LLM to also pick
up domain vocabulary (e.g. radiology phrasing).

Tier C (--tune-llm): full LLM unfrozen. Needs >10k samples and noticeably more
VRAM; provided as an escape hatch.

Usage (Tier A, single GPU):

    cd simulated_radiologist
    python training/train.py \
        --manifest training/lung_train.jsonl \
        --images-dir /home/gyf/yc/lnagent/shenzhen_processed/images \
        --masks-dir  /home/gyf/yc/lnagent/shenzhen_processed/masks \
        --output-dir checkpoints/dam_lung_tierA \
        --batch-size 4 --num-epochs 3 --lr 1e-4

Multi-GPU: launch with `torchrun --nproc_per_node=N training/train.py ...`.
"""

import argparse
import os
import sys

import torch
from transformers import Trainer, TrainingArguments, TrainerCallback

# Make `dam` and the sibling `training` package importable when running from the repo root.
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, HERE)

from dam import DescribeAnythingModel, disable_torch_init  # noqa: E402
from dataset import LungCaptionDataset                     # noqa: E402
from collate import DAMCollator                            # noqa: E402


# ----------------------------- freezing helpers -----------------------------

def configure_trainable(model, *, tune_llm, tune_vision_tower, tune_mm_projector,
                        tune_context_provider):
    """Mirror config flags + requires_grad. Both must agree:
    - config.tune_* drives freezed_module_patch() which forces eval() each step
    - requires_grad drives the optimizer
    """
    model.config.tune_language_model = tune_llm
    model.config.tune_vision_tower = tune_vision_tower
    model.config.tune_mm_projector = tune_mm_projector
    model.config.tune_context_provider = tune_context_provider

    for p in model.parameters():
        p.requires_grad = False

    if tune_llm:
        for p in model.llm.parameters():
            p.requires_grad = True
    if tune_vision_tower and model.get_vision_tower() is not None:
        for p in model.vision_tower.parameters():
            p.requires_grad = True
    if tune_mm_projector and model.get_mm_projector() is not None:
        for p in model.mm_projector.parameters():
            p.requires_grad = True
    if tune_context_provider and model.get_context_provider() is not None:
        for p in model.context_provider.parameters():
            p.requires_grad = True


def merge_and_unwrap_lora(llm):
    """In-place: fold LoRA deltas into base weights and replace every
    LoraLayer with its (now-merged) base Linear.

    Why this matters at save time: peft.inject_adapter_in_model wraps each
    target nn.Linear with a LoraLinear whose state_dict keys look like
    `q_proj.base_layer.weight` / `q_proj.lora_A.default.weight`. Writing
    that directly via DAM's save_pretrained produces a checkpoint that
    reload tries to load into a plain LlamaForCausalLM expecting
    `q_proj.weight` — every attention weight ends up missing and gets
    randomly reinitialized, bricking the LLM. Merging first (so the delta
    is folded into base_layer.weight) and then swapping the LoraLayer out
    for its base Linear gives us back the flat key layout.
    """
    try:
        from peft.tuners.lora import LoraLayer
    except ImportError:
        from peft.tuners.lora.layer import LoraLayer
    targets = [(name, mod) for name, mod in llm.named_modules() if isinstance(mod, LoraLayer)]
    for name, module in targets:
        module.merge()
        parent_path, _, attr = name.rpartition(".")
        parent = llm.get_submodule(parent_path) if parent_path else llm
        setattr(parent, attr, module.base_layer)
    return len(targets)


def attach_lora(model, r, alpha, dropout, lora_mlp=False):
    """Inject LoRA adapters into the LLM's attention projections, in-place.

    We use peft.inject_adapter_in_model rather than get_peft_model so that
    `model.llm` keeps its original class — llava_arch.encode_images calls
    `self.llm.model.embed_tokens(...)` which would break if we wrapped the LLM
    in a PeftModel.
    """
    try:
        from peft import LoraConfig, inject_adapter_in_model
    except ImportError as e:
        raise ImportError("LoRA training requires peft >= 0.5.0 (`pip install peft`).") from e

    # When the goal is to teach the LLM new domain vocabulary (e.g. radiology
    # descriptors like "spiculated margin", "ground-glass opacity") rather than
    # just nudge attention, also adapting the MLP layers gives the model
    # somewhere to actually store those new mappings. Attention-only LoRA is
    # cheap and works for style/format adaptation; +MLP roughly doubles the
    # adapter size but is the right call for genuine vocabulary learning.
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
    if lora_mlp:
        target_modules += ["gate_proj", "up_proj", "down_proj"]

    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    inject_adapter_in_model(lora_cfg, model.llm, adapter_name="default")

    # Adapter params are added with requires_grad=True by inject_adapter_in_model.
    # Make doubly sure the base LLM weights stay frozen even though we just
    # injected new layers — only lora_A / lora_B should be trainable.
    for n, p in model.llm.named_parameters():
        if "lora_" not in n:
            p.requires_grad = False


class WeightedTrainer(Trainer):
    """Trainer subclass that uses a WeightedRandomSampler on the train set.

    HF Trainer in transformers 5.x picks the sampler via `_get_train_sampler`.
    We override it to return a WeightedRandomSampler constructed from
    per-sample weights precomputed by LungCaptionDataset.compute_sample_weights.
    """
    def __init__(self, *args, sample_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._sample_weights = sample_weights

    def _get_train_sampler(self, *args, **kwargs):
        if self._sample_weights is None:
            return super()._get_train_sampler(*args, **kwargs)
        from torch.utils.data import WeightedRandomSampler
        n = len(self.train_dataset)
        return WeightedRandomSampler(
            weights=self._sample_weights,
            num_samples=n,
            replacement=True,
        )


class AxisHeadTrainer(WeightedTrainer):
    """Trainer with v6f auxiliary per-axis classification loss.

    Total loss = LM CE + ``axis_loss_weight`` * axis_heads CE/BCE on
    mean-pooled ``encode_images_with_context`` features.
    """

    def __init__(
        self,
        *args,
        axis_heads=None,
        axis_loss_weight: float = 1.0,
        sample_weights=None,
        **kwargs,
    ):
        super().__init__(*args, sample_weights=sample_weights, **kwargs)
        self.axis_heads = axis_heads
        self.axis_loss_weight = float(axis_loss_weight)

    def create_optimizer(self):
        """Include axis-head params alongside DAM trainables."""
        opt = super().create_optimizer()
        if self.axis_heads is None or opt is None:
            return opt
        existing = {id(p) for g in opt.param_groups for p in g["params"]}
        extra = [
            p
            for p in self.axis_heads.parameters()
            if p.requires_grad and id(p) not in existing
        ]
        if extra:
            opt.add_param_group(
                {"params": extra, "weight_decay": self.args.weight_decay}
            )
            print(f"[v6f] optimizer += {sum(p.numel() for p in extra)/1e6:.3f}M axis-head params")
        return opt

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        from axis_vocab import CATEGORICAL_AXES, MULTI_LABEL_AXES

        axis_keys = [f"axis_{a}" for a in list(CATEGORICAL_AXES) + list(MULTI_LABEL_AXES)]
        axis_labels = {}
        model_inputs = dict(inputs)
        for k in axis_keys:
            if k in model_inputs:
                axis_labels[k[len("axis_"):]] = model_inputs.pop(k)

        if self.axis_heads is None or not axis_labels:
            outputs = model(**model_inputs)
            lm_loss = outputs.loss if hasattr(outputs, "loss") else outputs["loss"]
            return (lm_loss, outputs) if return_outputs else lm_loss

        # Reuse visual tokens from the LM forward instead of a second
        # encode_images_with_context. A second call sees fp32 `images` from
        # the Trainer while vision/context LayerNorms stay fp16, which raises
        # "expected scalar type Half but found Float". Caching also halves
        # vision compute.
        raw = model.module if hasattr(model, "module") else model
        cached = {}
        orig_encode = raw.encode_images_with_context

        def _encode_and_cache(images):
            feats = orig_encode(images)
            cached["feats"] = feats
            return feats

        raw.encode_images_with_context = _encode_and_cache
        try:
            outputs = model(**model_inputs)
        finally:
            raw.encode_images_with_context = orig_encode

        lm_loss = outputs.loss if hasattr(outputs, "loss") else outputs["loss"]
        if "feats" not in cached:
            raise RuntimeError(
                "v6f axis heads: encode_images_with_context was not called "
                "during LM forward; cannot pool visual features."
            )

        feats = cached["feats"]
        if feats.dim() != 3:
            raise RuntimeError(
                f"encode_images_with_context expected [B,T,H], got {tuple(feats.shape)}"
            )
        pooled = feats.mean(dim=1)
        head_dtype = next(self.axis_heads.parameters()).dtype
        if pooled.dtype != head_dtype:
            pooled = pooled.to(dtype=head_dtype)

        labels_dev = {k: v.to(pooled.device) for k, v in axis_labels.items()}
        axis_loss, stats = self.axis_heads.compute_loss(pooled, labels_dev)
        total = lm_loss + self.axis_loss_weight * axis_loss

        if self.state.global_step % max(self.args.logging_steps, 1) == 0:
            dens = stats.get("density_acc")
            lobe = stats.get("lobe_acc")
            print(
                f"[axis] step={self.state.global_step}  "
                f"lm={float(lm_loss.detach()):.4f}  "
                f"axis={float(axis_loss.detach()):.4f}  "
                f"density_acc={dens}  lobe_acc={lobe}",
                flush=True,
            )

        return (total, outputs) if return_outputs else total


class StdoutLogCallback(TrainerCallback):
    """Print loss / lr / grad_norm to stdout on every log step.

    HF Trainer in transformers 5.x uses a tqdm progress bar by default; the
    dict-format log lines it emits via print() get clobbered by the next
    tqdm refresh (\\r), making them invisible in piped log files. This
    callback bypasses that by writing a fresh newline-terminated line to
    stdout, with explicit flush so it survives buffering.
    """
    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        # Skip the train_runtime summary line — Trainer prints that itself.
        if "train_runtime" in logs:
            return
        step = state.global_step
        epoch = logs.get("epoch", state.epoch)
        loss = logs.get("loss")
        lr = logs.get("learning_rate")
        gn = logs.get("grad_norm")
        parts = [f"step={step:5d}"]
        if epoch is not None: parts.append(f"epoch={float(epoch):.2f}")
        if loss is not None: parts.append(f"loss={float(loss):.4f}")
        if lr is not None: parts.append(f"lr={float(lr):.2e}")
        if gn is not None: parts.append(f"grad_norm={float(gn):.3f}")
        print("[train] " + "  ".join(parts), flush=True)


def print_trainable_summary(model):
    total = 0
    trainable = 0
    by_module = {}
    for n, p in model.named_parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
            top = n.split(".")[0]
            by_module[top] = by_module.get(top, 0) + p.numel()
    print(f"[params] total={total/1e6:.1f}M  trainable={trainable/1e6:.2f}M "
          f"({100*trainable/total:.2f}%)")
    for k, v in sorted(by_module.items(), key=lambda x: -x[1]):
        print(f"         · {k}: {v/1e6:.2f}M")


# --------------------------------- main ------------------------------------

def parse_args():
    ap = argparse.ArgumentParser()
    # data
    ap.add_argument("--manifest", required=True, help="JSONL manifest of {image,mask,caption}")
    ap.add_argument("--images-dir", required=True)
    ap.add_argument("--masks-dir", required=True)
    # model
    ap.add_argument("--model-path", default="nvidia/DAM-3B")
    ap.add_argument("--conv-mode", default="v1")
    ap.add_argument("--prompt-mode", default="full+focal_crop")
    ap.add_argument("--max-length", type=int, default=2048)
    # output
    ap.add_argument("--output-dir", required=True)
    # training
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--num-epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--save-steps", type=int, default=500)
    ap.add_argument("--logging-steps", type=int, default=10)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--gradient-checkpointing", action="store_true")
    # freezing tier
    ap.add_argument("--tune-llm", action="store_true",
                    help="Tier C: unfreeze the entire LLM (needs lots of VRAM/data).")
    ap.add_argument("--no-tune-mm-projector", action="store_true")
    # NOTE: context_provider is ~411M params on DAM-3B. Training it on a small
    # dataset (<5k samples) at 100k+ params/sample is a fast track to template
    # memorization. We default it to FROZEN; pass --tune-context-provider to
    # opt in when you have enough data.
    ap.add_argument("--tune-context-provider", action="store_true",
                    help="Unfreeze the 411M-param context_provider. Only do this "
                         "with several thousand+ samples.")
    ap.add_argument("--tune-vision-tower", action="store_true",
                    help="Rare. Only useful when source domain is very different.")
    # sampling
    ap.add_argument("--weighted-sampler", action="store_true",
                    help="Use inverse-frequency sample weights to counter the "
                         "class bias observed in the baseline run (majority-class "
                         "collapse on lobe/margin/interface).")
    # lora
    ap.add_argument("--use-lora", action="store_true",
                    help="Tier B: inject LoRA adapters into the LLM attention.")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lora-mlp", action="store_true",
                    help="Also LoRA-adapt the LLM's MLP (gate/up/down_proj). "
                         "Recommended when you want the LLM to LEARN new domain "
                         "vocabulary, not just adapt style.")
    # v6f — per-axis classification heads
    ap.add_argument(
        "--axis-heads",
        action="store_true",
        help="v6f: attach linear classification heads on pooled "
             "mm_projector features; joint CE/BCE + LM loss.",
    )
    ap.add_argument(
        "--axis-loss-weight",
        type=float,
        default=1.0,
        help="Weight on the v6f axis-head loss relative to LM CE (default 1.0).",
    )
    ap.add_argument(
        "--axis-heads-dropout",
        type=float,
        default=0.1,
        help="Dropout before axis-head logits (default 0.1).",
    )
    return ap.parse_args()


def main():
    args = parse_args()

    print(f"[load] DescribeAnythingModel from {args.model_path}")
    disable_torch_init()
    dam = DescribeAnythingModel(
        model_path=args.model_path,
        conv_mode=args.conv_mode,
        prompt_mode=args.prompt_mode,
    )
    model = dam.model            # the raw LlavaLlamaModel
    tokenizer = dam.tokenizer

    # Configure freezing.
    configure_trainable(
        model,
        tune_llm=args.tune_llm,
        tune_vision_tower=args.tune_vision_tower,
        tune_mm_projector=not args.no_tune_mm_projector,
        tune_context_provider=args.tune_context_provider,
    )

    # DAM's repack_multimodal_data reads self.llm.pad_token_id directly, but
    # transformers >= 5.0 only exposes pad_token_id via model.config. Set it
    # explicitly so the training-mode forward path doesn't crash.
    if not hasattr(model.llm, "pad_token_id") or model.llm.pad_token_id is None:
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        model.llm.pad_token_id = pad_id

    # Optional LoRA on top of (frozen) LLM.
    if args.use_lora:
        if args.tune_llm:
            print("[lora] --use-lora overrides --tune-llm: base LLM stays frozen, "
                  "only LoRA adapters are trained.")
            model.config.tune_language_model = False
        attach_lora(model, args.lora_r, args.lora_alpha, args.lora_dropout,
                    lora_mlp=args.lora_mlp)

    # Cast trainable params to fp32 (HF Trainer + AMP convention: keep
    # trainable params in fp32 master weights, frozen params in fp16).
    for p in model.parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()

    if args.gradient_checkpointing:
        # Enable on the underlying LLM. The vision/projector forward is small
        # so checkpointing those gives little benefit.
        model.llm.gradient_checkpointing_enable()
        model.llm.enable_input_require_grads()

    # v6f axis heads (optional).
    axis_heads = None
    if args.axis_heads:
        from axis_heads import AxisClassificationHeads

        hidden = int(getattr(model.config, "hidden_size", 2560))
        axis_heads = AxisClassificationHeads(
            hidden_size=hidden, dropout=args.axis_heads_dropout
        )
        # Keep heads on same device as the model; fp32 master weights.
        device = next(model.parameters()).device
        axis_heads = axis_heads.to(device=device, dtype=torch.float32)
        n_heads = sum(p.numel() for p in axis_heads.parameters())
        print(
            f"[v6f] axis heads ON  hidden={hidden}  params={n_heads/1e6:.3f}M  "
            f"loss_weight={args.axis_loss_weight}"
        )

    print_trainable_summary(model)
    if axis_heads is not None:
        n_h = sum(p.numel() for p in axis_heads.parameters() if p.requires_grad)
        print(f"[params] axis_heads trainable: {n_h/1e6:.3f}M")

    # Dataset / collator.
    train_set = LungCaptionDataset(
        manifest_path=args.manifest,
        images_dir=args.images_dir,
        masks_dir=args.masks_dir,
        dam=dam,
    )
    collator = DAMCollator(
        tokenizer,
        conv_mode=args.conv_mode,
        max_length=args.max_length,
        include_axis_labels=bool(args.axis_heads),
    )

    # Trainer.
    targs = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.num_epochs,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        # Disable tqdm so our StdoutLogCallback's print() lines don't get
        # carriage-returned over by the next progress-bar refresh.
        disable_tqdm=True,
        # We do our own end-of-training save below instead of going through
        # HF Trainer's save path. Reasons:
        #   1. DAM's LlavaMetaModel.save_pretrained doesn't accept the
        #      safe_serialization kwarg HF Trainer passes.
        #   2. HF Trainer would serialize the full 3.5GB state_dict on every
        #      checkpoint, but we only need to persist the ~43M trainable
        #      params (LoRA adapter + mm_projector).
        save_strategy="no",
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        dataloader_num_workers=args.num_workers,
        remove_unused_columns=False,            # we feed `images` which Trainer would otherwise drop
        report_to=[],
        gradient_checkpointing=False,           # we already enabled it on the LLM submodule
        ddp_find_unused_parameters=True,        # frozen submodules → some params have no grad
    )

    # HF Trainer auto-wraps with nn.DataParallel when n_gpu > 1 and we are
    # NOT under torch.distributed. DAM's SigLIP vision tower then blows up
    # with StopIteration inside transformers' `.device` property (empty
    # parameter iterator on the DataParallel replica). Multi-GPU must go
    # through torchrun/DDP; for plain `python train.py` pin one GPU.
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if targs.n_gpu > 1 and world_size == 1:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "(all)")
        print(
            f"[warn] {targs.n_gpu} GPUs visible (CUDA_VISIBLE_DEVICES={visible}) "
            f"but not launched with torchrun; forcing single-GPU to avoid "
            f"broken DataParallel. For multi-GPU use:\n"
            f"  torchrun --nproc_per_node=N training/train.py ...\n"
            f"Or pin one device:\n"
            f"  CUDA_VISIBLE_DEVICES=0 python training/train.py ..."
        )
        targs._n_gpu = 1

    # transformers >= 5.0 renamed `tokenizer=` to `processing_class=`. Pass via
    # kwargs so the same script works on both 4.x and 5.x without a hard dep.
    trainer_kwargs = dict(
        model=model,
        args=targs,
        train_dataset=train_set,
        data_collator=collator,
        callbacks=[StdoutLogCallback()],
    )
    import inspect
    if args.axis_heads:
        trainer_cls = AxisHeadTrainer
        trainer_kwargs["axis_heads"] = axis_heads
        trainer_kwargs["axis_loss_weight"] = args.axis_loss_weight
        if args.weighted_sampler:
            trainer_kwargs["sample_weights"] = train_set.compute_sample_weights()
    elif args.weighted_sampler:
        trainer_cls = WeightedTrainer
        trainer_kwargs["sample_weights"] = train_set.compute_sample_weights()
    else:
        trainer_cls = Trainer
    # Inspect the BASE Trainer signature, not trainer_cls (which may be a
    # subclass using *args/**kwargs that would hide the processing_class kwarg).
    if "processing_class" in inspect.signature(Trainer.__init__).parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = trainer_cls(**trainer_kwargs)

    trainer.train()

    # End-of-training save. Two outputs:
    #   1. {output_dir}/final/        — full DAM partitioned checkpoint (heavy
    #                                   but immediately loadable via
    #                                   DescribeAnythingModel(model_path=...)).
    #   2. {output_dir}/lora_adapter/ — just the LoRA delta (~25M, peft format)
    #                                   plus the trained mm_projector. Useful
    #                                   for stacking/swapping adapters later.
    # Save the LoRA adapter + mm_projector FIRST, before we merge-and-unwrap
    # the LoRA layers. Otherwise merge_and_unwrap eats the adapter state.
    if args.use_lora:
        adapter_dir = os.path.join(args.output_dir, "lora_adapter")
        os.makedirs(adapter_dir, exist_ok=True)
        print(f"[save] writing LoRA delta + mm_projector to {adapter_dir}")
        lora_sd = {k: v.detach().cpu()
                   for k, v in model.llm.state_dict().items() if "lora_" in k}
        torch.save(lora_sd, os.path.join(adapter_dir, "lora_params.pt"))
        proj_sd = {k: v.detach().cpu() for k, v in model.mm_projector.state_dict().items()}
        torch.save(proj_sd, os.path.join(adapter_dir, "mm_projector.pt"))
        n_lora = sum(v.numel() for v in lora_sd.values())
        n_proj = sum(v.numel() for v in proj_sd.values())
        print(f"  lora params: {n_lora/1e6:.2f}M  |  mm_projector: {n_proj/1e6:.2f}M")

        # Now merge the LoRA deltas into the base LLM weights and unwrap the
        # LoraLayers so the subsequent save_pretrained writes a flat state
        # dict (q_proj.weight, not q_proj.base_layer.weight). Without this,
        # reloading from `final/` produces garbage output — see bug #9 in
        # TRAINING_NOTES.md.
        n_merged = merge_and_unwrap_lora(model.llm)
        print(f"[merge] folded {n_merged} LoRA layers into base weights")

    save_dir = os.path.join(args.output_dir, "final")
    os.makedirs(save_dir, exist_ok=True)
    print(f"[save] writing full DAM partitioned checkpoint to {save_dir}")
    # DAM's wrapper attaches the SiglipImageProcessor to model.config so the
    # inference path can find it (describe_anything_model.py:46). It's not
    # JSON-serializable, so config.save_pretrained() blows up. Pop it for the
    # duration of the save and restore afterwards.
    saved_image_processor = getattr(model.config, "image_processor", None)
    if saved_image_processor is not None:
        delattr(model.config, "image_processor")
    try:
        model.save_pretrained(save_dir)
    finally:
        if saved_image_processor is not None:
            model.config.image_processor = saved_image_processor
    llm_save_dir = os.path.join(save_dir, "llm")
    tokenizer.save_pretrained(llm_save_dir)

    # transformers 5.0's LLaMA tokenizer.save_pretrained no longer writes
    # special_tokens_map.json (the info lives in tokenizer.json now). But
    # DAM's has_tokenizer() in dam/model/language_model/builder.py still
    # gates on the presence of that file, and falls through to a
    # double-nested "llm/llm" lookup if it's missing — causing reload to
    # fail. Write a minimal file to satisfy the check.
    stm_path = os.path.join(llm_save_dir, "special_tokens_map.json")
    if not os.path.exists(stm_path):
        import json as _json
        stm = {}
        for attr in ("bos_token", "eos_token", "unk_token", "pad_token"):
            tok = getattr(tokenizer, attr, None)
            if tok is not None:
                stm[attr] = str(tok)
        with open(stm_path, "w") as f:
            _json.dump(stm, f, indent=2)
        print(f"  wrote {stm_path}")

    if axis_heads is not None:
        heads_path = os.path.join(save_dir, "axis_heads.pt")
        torch.save(
            {
                "state_dict": {k: v.detach().cpu() for k, v in axis_heads.state_dict().items()},
                "hidden_size": int(getattr(model.config, "hidden_size", 2560)),
                "dropout": float(args.axis_heads_dropout),
                "axis_loss_weight": float(args.axis_loss_weight),
            },
            heads_path,
        )
        print(f"[save] wrote v6f axis heads → {heads_path}")

    print("[done]")


if __name__ == "__main__":
    main()
