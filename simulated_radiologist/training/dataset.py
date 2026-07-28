# Dataset for DAM finetuning.
#
# A sample is a (image, mask, caption) triple. The 8-channel image tensor is
# built using DAM's own get_image_tensor() so the preprocessing is bit-exact
# with inference (full + focal_crop, RGB + 1-channel mask per crop).
#
# The DataLoader is intended to run with num_workers=0 by default because
# get_image_tensor() returns a CUDA tensor; we move it back to CPU here so
# the dataset is also safe with worker subprocesses if you ever raise the
# worker count.

import json
import os
import re
from collections import Counter
from typing import List, Optional

import torch
from PIL import Image
from torch.utils.data import Dataset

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


def resolve_filename(directory: str, filename: str) -> str:
    """Return an existing filename, tolerating manifest/disk case mismatch.

    The Shenzhen assets are stored as lowercase ``p*.png`` while older
    manifests contain a mixture of ``P*.png`` and lowercase names.  Prefer an
    exact match so this remains safe for datasets where case is meaningful,
    then fall back to the lowercase variant used by this dataset.
    """
    if os.path.exists(os.path.join(directory, filename)):
        return filename
    lower = filename.lower()
    if lower != filename and os.path.exists(os.path.join(directory, lower)):
        return lower
    return filename


class LungCaptionDataset(Dataset):
    """Reads a JSONL manifest where each line is:

        {"image": "x.png", "mask": "x.png", "caption": "...", "prompt": "..."}

    `mask` and `prompt` are optional — if `mask` is missing it defaults to the
    same filename as `image`, and if `prompt` is missing it falls back to
    DEFAULT_PROMPT (the radiology prompt used at inference time).
    """

    def __init__(
        self,
        manifest_path: str,
        images_dir: str,
        masks_dir: str,
        dam,                       # an already-loaded DescribeAnythingModel
        default_prompt: str = DEFAULT_PROMPT,
        skip_missing: bool = True,
    ):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.dam = dam
        self.default_prompt = default_prompt
        self.crop_mode, self.crop_mode2 = dam.prompt_mode.split("+")
        assert self.crop_mode == "full", \
            "Training assumes prompt_mode 'full+focal_crop' so the first crop is the untouched image."

        records = []
        with open(manifest_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                records.append(json.loads(line))

        if skip_missing:
            kept = []
            for r in records:
                r = dict(r)
                r["image"] = resolve_filename(images_dir, r["image"])
                r["mask"] = resolve_filename(
                    masks_dir, r.get("mask", r["image"])
                )
                img_p = os.path.join(images_dir, r["image"])
                msk_p = os.path.join(masks_dir, r["mask"])
                if os.path.exists(img_p) and os.path.exists(msk_p):
                    kept.append(r)
            print(f"[LungCaptionDataset] manifest={manifest_path} "
                  f"loaded={len(records)} kept={len(kept)}")
            records = kept

        self.records = records

    def compute_sample_weights(self, clip_ratio: float = 8.0) -> torch.Tensor:
        """Return per-sample weights for WeightedRandomSampler.

        Rationale (v4): the earlier additive / 3-axis version produced a max/min
        ratio of only ~3x, which was too weak to dislodge majority-class attractors
        on margin (71% lobulation), adjacent (71% vascular convergence), density
        (46% ground-glass), morphology (56% round-to-oval), and bronchial_sign
        (72% False). Post-training eval on v3 showed 100% mode-collapse on 5 of
        those 6 axes even after paraphrase augmentation + smaller LoRA.

        New design:
          * **Multiplicative** combination: w = ∏_axis 1/freq_axis(class_of_sample_on_axis).
            A sample that is minority on TWO axes gets its inverse-freq factors
            multiplied, pushing it far more strongly to the top of the sampler
            than a sample that's only minority on one axis.
          * **6 axes** instead of 3: add density, morphology, adjacent,
            bronchial_sign. interface dropped because it correlates strongly with
            margin and was already improving.
          * **Clip max/min to `clip_ratio`** so no single extreme-minority sample
            can dominate the sampler and starve the rest of the batch. clip_ratio
            = 8 means the most-oversampled record is seen ~8x as often as the
            least-oversampled, which is strong but not pathological on 6k records.
          * Normalize so sum(weights) == len(records) → effective dataset size
            per epoch stays the same.

        Keyed by the underlying **image filename** rather than per-record. This
        matters because each original image in the paraphrased manifest appears
        5 times (1 original + 4 paraphrases). If we computed weights per record,
        the inverse-frequency on a 5-way-duplicated minority would be identical
        to that on a 5-way-duplicated majority — the paraphrase expansion would
        cancel the imbalance-signal. Computing per unique image first, then
        broadcasting to all its records, preserves the original class ratios
        correctly.
        """
        lobe_re = re.compile(r"in the ([a-z ]+ lobe)", re.IGNORECASE)

        def lobe_of(cap):
            m = lobe_re.search(cap)
            return m.group(1).lower() if m else "?"

        def density_of(cap):
            c = cap.lower()
            for d in ("ground-glass", "part-solid", "solid"):
                if d in c:
                    return d
            return "?"

        def morph_of(cap):
            c = cap.lower()
            if "round-to-oval" in c: return "round-to-oval"
            if "irregular" in c: return "irregular"
            return "?"

        def margin_key(cap):
            c = cap.lower()
            if "no specific features" in c: return "none"
            bits = []
            if "lobulation" in c: bits.append("L")
            if "nodule sign" in c: bits.append("N")
            return "".join(bits) or "none"

        def adjacent_key(cap):
            c = cap.lower()
            if "no adjacent changes" in c: return "none"
            bits = []
            if "vascular convergence" in c: bits.append("V")
            if "pleural indentation" in c: bits.append("P")
            return "".join(bits) or "none"

        def bronchial_key(cap):
            return "pos" if "bronchial sign is observed" in cap.lower() else "neg"

        # ---- bucket per unique image ----
        # Use the FIRST record for each image to assign its axis classes (all
        # paraphrases of the same image encode the same facts by construction).
        first_by_image = {}
        for r in self.records:
            key = r["image"]
            if key not in first_by_image:
                first_by_image[key] = r

        image_classes = {}
        for img, r in first_by_image.items():
            cap = r["caption"]
            image_classes[img] = {
                "lobe":       lobe_of(cap),
                "density":    density_of(cap),
                "morph":      morph_of(cap),
                "margin":     margin_key(cap),
                "adjacent":   adjacent_key(cap),
                "bronchial":  bronchial_key(cap),
            }

        # Frequencies across unique images (not records), so paraphrase count
        # doesn't contaminate the distribution.
        freqs = {ax: Counter(image_classes[i][ax] for i in image_classes)
                 for ax in ("lobe", "density", "morph", "margin", "adjacent", "bronchial")}

        # Per-image multiplicative weight.
        raw_img_w = {}
        for img, cls in image_classes.items():
            w = 1.0
            for ax, v in cls.items():
                w *= 1.0 / freqs[ax][v]
            raw_img_w[img] = w

        # Clip max/min ratio. Take geometric mean as the anchor so clipping is
        # symmetric on a log scale.
        import math
        import statistics
        log_ws = [math.log(w) for w in raw_img_w.values()]
        anchor = math.exp(statistics.median(log_ws))
        lo, hi = anchor / math.sqrt(clip_ratio), anchor * math.sqrt(clip_ratio)
        clipped = {img: min(max(w, lo), hi) for img, w in raw_img_w.items()}

        # Broadcast image-weights to records.
        N = len(self.records)
        weights = torch.zeros(N, dtype=torch.double)
        for i, r in enumerate(self.records):
            weights[i] = clipped[r["image"]]

        # Normalize so sum == N (keeps epoch step count unchanged).
        weights *= N / weights.sum()

        # Diagnostics.
        print("[sampler] per-axis class counts (by unique image):")
        for ax in freqs:
            total = sum(freqs[ax].values())
            top = dict(freqs[ax].most_common())
            pct = {k: f"{100*v/total:.0f}%" for k, v in top.items()}
            print(f"  {ax:<10s}: {pct}")
        wmin, wmed, wmax = weights.min().item(), weights.median().item(), weights.max().item()
        print(f"[sampler] record weight stats: min={wmin:.4f}  median={wmed:.4f}  "
              f"max={wmax:.4f}  (max/min={wmax/wmin:.2f}x)")
        print(f"[sampler] effective: images={len(image_classes)}  records={N}  "
              f"clip_ratio={clip_ratio}")
        return weights

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        img_path = os.path.join(self.images_dir, rec["image"])
        msk_path = os.path.join(self.masks_dir, rec.get("mask", rec["image"]))

        image_pil = Image.open(img_path).convert("RGB")
        mask_pil = Image.open(msk_path).convert("L")

        # Reuse DAM's own preprocessing → [1, 8, H, W] fp16 cuda tensor.
        image_tensor = self.dam.get_image_tensor(
            image_pil, mask_pil,
            crop_mode=self.crop_mode, crop_mode2=self.crop_mode2,
        )
        # Drop the leading singleton batch dim and move to CPU; the collate_fn
        # restacks and ships the whole batch back to GPU in one shot. Keeping
        # tensors on CPU here means num_workers > 0 stays usable.
        image_tensor = image_tensor[0].to("cpu")

        return {
            "image_tensor": image_tensor,                   # [8, H, W] fp16
            "prompt": rec.get("prompt") or self.default_prompt,
            "caption": rec["caption"],
            "axis_labels": self._axis_labels_for(rec["caption"]),
        }

    @staticmethod
    def _axis_labels_for(caption: str) -> dict:
        """Parse caption into tensors for v6f axis heads (always attached)."""
        from evaluate_finetuned import parse_caption
        from axis_vocab import encode_axes

        return encode_axes(parse_caption(caption))

