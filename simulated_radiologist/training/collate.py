# Collate function for DAM finetuning.
#
# Builds the per-batch tensors that LlavaLlamaModel.forward() expects:
#   input_ids       [B, L]   token ids with IMAGE_TOKEN_INDEX where <image> appears
#   attention_mask  [B, L]
#   labels          [B, L]   = input_ids with everything before the assistant
#                              response masked to -100 (IGNORE_INDEX)
#   images          [B, 8, H, W]   stacked 8-channel image tensors
#   axis_*          (optional) v6f per-axis supervision tensors
#
# Label-masking strategy (mirrors LLaVA's preprocess_v1):
#
#   1. Build the "prefix" = full conversation up to and including the
#      " ASSISTANT: " separator, WITHOUT the response.
#   2. Build the "full"   = prefix + response + sep2 (which is "</s>" for v1).
#   3. Tokenize both with tokenizer_image_token. Set labels[:len(prefix)] = -100.
#
# This way the loss is computed only on the response tokens (and the trailing
# </s>), exactly matching what we want the model to learn to generate.

from typing import List, Dict
import torch

from dam.model.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from dam.model.conversation import conv_templates, SeparatorStyle
from dam.model.mm_utils import tokenizer_image_token

from axis_vocab import CATEGORICAL_AXES, MULTI_LABEL_AXES


class DAMCollator:
    def __init__(
        self,
        tokenizer,
        conv_mode: str = "v1",
        max_length: int = 2048,
        include_axis_labels: bool = False,
    ):
        self.tokenizer = tokenizer
        self.conv_mode = conv_mode
        self.max_length = max_length
        self.include_axis_labels = include_axis_labels

        # Sanity-check the template once: we only support templates where the
        # response is preceded by a fixed separator we can tokenize as a prefix.
        template = conv_templates[conv_mode]
        assert template.sep_style in (SeparatorStyle.TWO,), \
            f"DAMCollator currently supports SeparatorStyle.TWO templates " \
            f"(e.g. 'v1' / Vicuna). Got {template.sep_style}."
        self.template = template
        # For v1: roles=("USER","ASSISTANT"), sep=" ", sep2="</s>"
        # The string just before the response is " ASSISTANT: ".
        self.response_role_marker = f"{template.roles[1]}: "

    def _build_prompt_and_full(self, prompt_text: str, response_text: str):
        """Returns (prefix_str, full_str). The prefix ends with ' ASSISTANT: '
        so its tokenization gives the exact mask boundary."""
        conv = self.template.copy()
        conv.append_message(conv.roles[0], f"{DEFAULT_IMAGE_TOKEN}\n{prompt_text}")
        conv.append_message(conv.roles[1], None)
        prefix = conv.get_prompt()  # ends with "ASSISTANT:" (no trailing space in TWO style)

        # The TWO-style get_prompt for an unfilled assistant turn ends with
        # `role + ":"`. The space comes from sep=" " between USER and ASSISTANT
        # turns. We append " " to land exactly on " ASSISTANT: " and then the
        # response, then sep2 ("</s>") so the model learns to emit EOS.
        prefix_with_space = prefix + " "

        conv2 = self.template.copy()
        conv2.append_message(conv2.roles[0], f"{DEFAULT_IMAGE_TOKEN}\n{prompt_text}")
        conv2.append_message(conv2.roles[1], response_text)
        full = conv2.get_prompt()  # already ends with sep2 ("</s>")

        return prefix_with_space, full

    def __call__(self, samples: List[Dict]) -> Dict[str, torch.Tensor]:
        all_input_ids = []
        all_labels = []
        for s in samples:
            prefix_str, full_str = self._build_prompt_and_full(s["prompt"], s["caption"])

            full_ids = tokenizer_image_token(
                full_str, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
            )
            prefix_ids = tokenizer_image_token(
                prefix_str, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt"
            )

            full_ids = full_ids[: self.max_length]
            labels = full_ids.clone()
            n_prefix = min(prefix_ids.shape[0], full_ids.shape[0])
            labels[:n_prefix] = IGNORE_INDEX

            all_input_ids.append(full_ids)
            all_labels.append(labels)

        # Right-pad to max length in batch.
        max_len = max(t.shape[0] for t in all_input_ids)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id

        input_ids_padded = torch.full((len(samples), max_len), pad_id, dtype=torch.long)
        labels_padded = torch.full((len(samples), max_len), IGNORE_INDEX, dtype=torch.long)
        # NB: bool, not long. DAM's prepare_inputs_labels_for_multimodal casts
        # attention_mask back to whatever dtype we feed in, and downstream
        # repack_multimodal_data uses it for boolean masking. If we pass long,
        # the masking silently degenerates into advanced row indexing and the
        # token-count assertion in repack fails.
        attention_mask = torch.zeros((len(samples), max_len), dtype=torch.bool)

        for i, (ids, lbl) in enumerate(zip(all_input_ids, all_labels)):
            n = ids.shape[0]
            input_ids_padded[i, :n] = ids
            labels_padded[i, :n] = lbl
            attention_mask[i, :n] = True

        # Stack image tensors: each is [8, H, W] (DAM normalizes to a fixed
        # spatial size inside get_image_tensor, so direct stacking is safe).
        images = torch.stack([s["image_tensor"] for s in samples], dim=0)

        batch: Dict[str, torch.Tensor] = {
            "input_ids": input_ids_padded,
            "attention_mask": attention_mask,
            "labels": labels_padded,
            "images": images,
        }

        # v6f axis labels (only when training with --axis-heads).
        if (
            self.include_axis_labels
            and samples
            and "axis_labels" in samples[0]
            and samples[0]["axis_labels"]
        ):
            for axis in list(CATEGORICAL_AXES) + list(MULTI_LABEL_AXES):
                batch[f"axis_{axis}"] = torch.stack(
                    [s["axis_labels"][axis] for s in samples], dim=0
                )

        return batch
