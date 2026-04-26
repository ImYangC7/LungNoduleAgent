"""Reconstruct a merged (LoRA-folded) DAM checkpoint from the separately
saved lora_params.pt + mm_projector.pt.

We hit a nasty bug in the first training run: train.py saved the full model
via DAM's `save_pretrained` AFTER peft's `inject_adapter_in_model` had
replaced every `q/k/v/o/gate/up/down_proj` with a `LoraLinear` wrapper. That
put the saved state dict in LoRA-wrapped format:

    q_proj.base_layer.weight
    q_proj.lora_A.default.weight
    q_proj.lora_B.default.weight

But DAM's reload path builds a plain `LlamaForCausalLM` that expects a flat
`q_proj.weight`. On load, every attention/MLP weight came up MISSING and got
randomly re-initialized, turning the LLM into a gibberish generator.

This script recovers by:
  1. Loading base DAM from the HF hub.
  2. Injecting LoRA adapters (same config as training).
  3. Loading lora_params.pt into those adapters.
  4. Loading mm_projector.pt into the trained projector.
  5. Merging the LoRA deltas into the base weights AND replacing each
     LoraLinear with its (now-merged) base Linear, so the state dict
     comes out in the flat format DAM's reload path expects.
  6. Saving the merged checkpoint via DAM's partitioned save_pretrained.

After running this, the output directory is a normal DAM checkpoint that
loads cleanly via `DescribeAnythingModel(model_path=...)`.
"""

import argparse
import json
import os
import sys

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, REPO_ROOT)

from dam import DescribeAnythingModel, disable_torch_init  # noqa: E402


def attach_and_load_lora(model, lora_params_path, r, alpha, dropout, lora_mlp):
    from peft import LoraConfig, inject_adapter_in_model
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]
    if lora_mlp:
        target_modules += ["gate_proj", "up_proj", "down_proj"]
    cfg = LoraConfig(
        r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none",
        task_type="CAUSAL_LM", target_modules=target_modules,
    )
    inject_adapter_in_model(cfg, model.llm, adapter_name="default")
    lora_sd = torch.load(lora_params_path, map_location="cpu")
    missing, unexpected = model.llm.load_state_dict(lora_sd, strict=False)
    missing_lora = [k for k in missing if "lora_" in k]
    assert not missing_lora, f"still-missing lora keys: {missing_lora[:3]}..."
    assert not unexpected, f"unexpected keys in lora dump: {unexpected[:3]}..."
    print(f"  loaded {len(lora_sd)} lora tensors")


def merge_and_unwrap_lora(llm):
    """In-place: merge every LoraLayer into its base_layer.weight and then
    swap the LoraLayer out for the plain base Linear. After this, the state
    dict keys are the ordinary LLaMA names (q_proj.weight, etc.)."""
    try:
        from peft.tuners.lora import LoraLayer
    except ImportError:
        from peft.tuners.lora.layer import LoraLayer

    n_merged = 0
    # Collect first because we'll mutate the module tree.
    targets = [(name, mod) for name, mod in llm.named_modules() if isinstance(mod, LoraLayer)]
    for name, module in targets:
        module.merge()
        parent_path, _, attr = name.rpartition(".")
        parent = llm.get_submodule(parent_path) if parent_path else llm
        # Move the base Linear back in place.
        setattr(parent, attr, module.base_layer)
        n_merged += 1
    print(f"  merged + unwrapped {n_merged} LoRA layers")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="nvidia/DAM-3B")
    ap.add_argument("--adapter-dir", required=True,
                    help="Directory containing lora_params.pt and mm_projector.pt")
    ap.add_argument("--out-dir", required=True,
                    help="Where to write the merged DAM checkpoint")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lora-mlp", action="store_true", default=True)
    args = ap.parse_args()

    lora_path = os.path.join(args.adapter_dir, "lora_params.pt")
    proj_path = os.path.join(args.adapter_dir, "mm_projector.pt")
    assert os.path.exists(lora_path), f"missing {lora_path}"
    assert os.path.exists(proj_path), f"missing {proj_path}"

    print(f"[load] base DAM from {args.base_model}")
    disable_torch_init()
    dam = DescribeAnythingModel(
        model_path=args.base_model,
        conv_mode="v1",
        prompt_mode="full+focal_crop",
    )
    model = dam.model
    tokenizer = dam.tokenizer

    print(f"[lora] injecting and loading adapter from {lora_path}")
    attach_and_load_lora(
        model, lora_path,
        r=args.lora_r, alpha=args.lora_alpha,
        dropout=args.lora_dropout, lora_mlp=args.lora_mlp,
    )

    print(f"[proj] loading mm_projector from {proj_path}")
    proj_sd = torch.load(proj_path, map_location="cpu")
    missing, unexpected = model.mm_projector.load_state_dict(proj_sd, strict=True)
    assert not missing and not unexpected

    print("[merge] folding LoRA deltas into base weights and unwrapping LoraLayers")
    merge_and_unwrap_lora(model.llm)

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[save] writing merged DAM partitioned checkpoint to {args.out_dir}")
    # Same image_processor-pop trick as train.py.
    saved_ip = getattr(model.config, "image_processor", None)
    if saved_ip is not None:
        delattr(model.config, "image_processor")
    try:
        model.save_pretrained(args.out_dir)
    finally:
        if saved_ip is not None:
            model.config.image_processor = saved_ip

    llm_save = os.path.join(args.out_dir, "llm")
    tokenizer.save_pretrained(llm_save)
    # Same special_tokens_map.json fix as train.py.
    stm = os.path.join(llm_save, "special_tokens_map.json")
    if not os.path.exists(stm):
        with open(stm, "w") as f:
            json.dump({
                "bos_token": "<s>", "eos_token": "</s>",
                "unk_token": "<unk>", "pad_token": "<unk>",
            }, f, indent=2)
    print("[done]")


if __name__ == "__main__":
    main()
