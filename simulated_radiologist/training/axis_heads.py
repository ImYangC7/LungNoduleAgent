"""v6f — per-axis classification heads on pooled mm_projector features.

Input: mean-pooled ``encode_images_with_context`` output ``[B, hidden]``.
Single-label axes use Linear + CE; multi-label axes use Linear + BCEWithLogits.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from axis_vocab import (
    CATEGORICAL_AXES,
    IGNORE_INDEX,
    MULTI_LABEL_AXES,
)


class AxisClassificationHeads(nn.Module):
    """Small linear heads for each radiology caption axis."""

    def __init__(self, hidden_size: int = 2560, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.dropout = nn.Dropout(dropout)
        self.categorical = nn.ModuleDict(
            {axis: nn.Linear(hidden_size, len(vocab)) for axis, vocab in CATEGORICAL_AXES.items()}
        )
        self.multilabel = nn.ModuleDict(
            {axis: nn.Linear(hidden_size, len(vocab)) for axis, vocab in MULTI_LABEL_AXES.items()}
        )

    def forward(self, pooled: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return raw logits per axis. ``pooled`` is ``[B, H]``."""
        x = self.dropout(pooled)
        out: dict[str, torch.Tensor] = {}
        for axis, head in self.categorical.items():
            out[axis] = head(x)
        for axis, head in self.multilabel.items():
            out[axis] = head(x)
        return out

    def compute_loss(
        self,
        pooled: torch.Tensor,
        labels: dict[str, torch.Tensor],
        *,
        categorical_weight: float = 1.0,
        multilabel_weight: float = 0.5,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Joint CE + BCE loss. Returns (scalar loss, per-axis detach stats)."""
        logits = self.forward(pooled)
        losses: list[torch.Tensor] = []
        stats: dict[str, float] = {}

        for axis in CATEGORICAL_AXES:
            target = labels[axis]
            logit = logits[axis]
            # skip all-ignore batches
            valid = target != IGNORE_INDEX
            if valid.any():
                loss = F.cross_entropy(logit[valid], target[valid])
                losses.append(categorical_weight * loss)
                with torch.no_grad():
                    pred = logit[valid].argmax(dim=-1)
                    stats[f"{axis}_acc"] = float((pred == target[valid]).float().mean())
                    stats[f"{axis}_loss"] = float(loss.detach())
            else:
                stats[f"{axis}_acc"] = float("nan")
                stats[f"{axis}_loss"] = float("nan")

        for axis in MULTI_LABEL_AXES:
            target = labels[axis].float()
            logit = logits[axis]
            loss = F.binary_cross_entropy_with_logits(logit, target)
            losses.append(multilabel_weight * loss)
            with torch.no_grad():
                pred = (logit.sigmoid() >= 0.5).float()
                # element-wise accuracy
                stats[f"{axis}_acc"] = float((pred == target).float().mean())
                stats[f"{axis}_loss"] = float(loss.detach())

        if not losses:
            zero = pooled.new_zeros(())
            return zero, stats
        total = torch.stack(losses).sum()
        stats["axis_loss"] = float(total.detach())
        return total, stats


def pool_visual_features(model: Any, images: torch.Tensor) -> torch.Tensor:
    """Mean-pool mm_projector tokens → ``[B, H]``.

    Uses ``encode_images_with_context`` so context_provider + projector are
    in the graph (trainable when those modules have requires_grad).

    Casts ``images`` to the vision tower dtype before encode. VisionTower
    returns features as ``images.dtype``; leaving Trainer fp32 images would
    feed Float activations into fp16 LayerNorms
    (``expected scalar type Half but found Float``).
    """
    vt = model.get_vision_tower() if hasattr(model, "get_vision_tower") else None
    if vt is not None:
        images = images.to(device=vt.device, dtype=vt.dtype)
    else:
        param = next(model.parameters())
        images = images.to(device=param.device, dtype=param.dtype)

    feats = model.encode_images_with_context(images)  # [B, T, H]
    if feats.dim() != 3:
        raise RuntimeError(
            f"encode_images_with_context expected [B,T,H], got {tuple(feats.shape)}"
        )
    return feats.mean(dim=1)
