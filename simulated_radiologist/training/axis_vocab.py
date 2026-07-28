"""Shared axis vocabularies + caption→label encoders for v6f heads.

Kept in sync with ``evaluate_finetuned.parse_caption`` so train labels match
holdout scoring. Import ``parse_caption`` from there (single source of truth).
"""
from __future__ import annotations

from typing import Any

import torch

# Mirror evaluate_finetuned.py
LOBES = [
    "right upper lobe",
    "right middle lobe",
    "right lower lobe",
    "left upper lobe",
    "left lower lobe",
]
DENSITIES = ["ground-glass", "part-solid", "solid"]
MORPHS = ["round-to-oval", "irregular"]
MARGIN_POS = ["lobulation", "nodule sign"]
AIR_CAV = ["air bronchogram", "cavity", "calcification"]
INTERFACE = [
    "well defined",
    "smooth and sharp",
    "spiculation",
    "fibrous-cord",
    "acute-angle tapered",
]
ADJACENT = ["vascular convergence", "pleural indentation"]

# Single-label categorical axes → CE
CATEGORICAL_AXES: dict[str, list[str]] = {
    "lobe": LOBES,
    "density": DENSITIES,
    "morphology": MORPHS,
    "bronchial_sign": ["False", "True"],  # bool encoded as 0/1
}

# Multi-label set axes → BCE
MULTI_LABEL_AXES: dict[str, list[str]] = {
    "margin": MARGIN_POS,
    "air_cavity": AIR_CAV,
    "interface": INTERFACE,
    "adjacent": ADJACENT,
}

IGNORE_INDEX = -100


def encode_axes(parsed: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Convert ``parse_caption`` output into tensors for one sample.

    Returns
    -------
    dict
        * categorical: LongTensor scalar (IGNORE_INDEX if missing)
        * multi-label: FloatTensor multi-hot of shape [K]
    """
    out: dict[str, torch.Tensor] = {}

    for axis, vocab in CATEGORICAL_AXES.items():
        if axis == "bronchial_sign":
            val = parsed.get("bronchial_sign")
            if val is None:
                out[axis] = torch.tensor(IGNORE_INDEX, dtype=torch.long)
            else:
                out[axis] = torch.tensor(1 if val else 0, dtype=torch.long)
            continue
        raw = parsed.get(axis)
        if raw is None or raw not in vocab:
            out[axis] = torch.tensor(IGNORE_INDEX, dtype=torch.long)
        else:
            out[axis] = torch.tensor(vocab.index(raw), dtype=torch.long)

    for axis, vocab in MULTI_LABEL_AXES.items():
        s = parsed.get(axis)
        if s is None:
            s = frozenset()
        vec = torch.zeros(len(vocab), dtype=torch.float32)
        for i, name in enumerate(vocab):
            if name in s:
                vec[i] = 1.0
        out[axis] = vec

    return out


def decode_categorical(axis: str, idx: int) -> Any:
    if axis == "bronchial_sign":
        return bool(idx)
    vocab = CATEGORICAL_AXES[axis]
    if idx < 0 or idx >= len(vocab):
        return None
    return vocab[idx]


def decode_multilabel(axis: str, probs: torch.Tensor, thr: float = 0.5) -> frozenset:
    vocab = MULTI_LABEL_AXES[axis]
    return frozenset(vocab[i] for i, p in enumerate(probs.tolist()) if p >= thr)
