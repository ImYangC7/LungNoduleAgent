"""RepViT backbone for MMDetection, based on PK-YOLO.

Architecture reference:
  PK-YOLO (https://github.com/mkang315/PK-YOLO)
  RepViT: Revisiting Mobile CNN From ViT Perspective (arXiv 2307.09283)

The PK-YOLO Backbone passes images through a RepViT network and outputs
5 multi-scale feature maps at strides 2/4/8/16/32.  For a standard FPN
detector (RetinaNet, Faster R-CNN, …) we expose out_indices=(2, 3, 4)
which selects the P3/P4/P5 feature maps:

    index  stride  channels
    -----  ------  --------
      0       2      64
      1       4     128
      2       8     256   ← P3 (default start)
      3      16     512   ← P4
      4      32    1024   ← P5

Usage (MMDetection config):
    backbone=dict(
        type='RepViTBackbone',
        out_indices=(2, 3, 4))
    neck=dict(
        type='FPN',
        in_channels=[256, 512, 1024],
        out_channels=256,
        num_outs=5)
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch.nn as nn
from mmengine.model import BaseModule

from mmdet.registry import MODELS

# ---------------------------------------------------------------------------
# Bootstrap the self-contained pk_yolo package
# ---------------------------------------------------------------------------
import importlib
importlib.import_module("mmdet.models.pk_yolo")   # runs pk_yolo/__init__.py → sys.path inject

from models.repvit import RepViT  # noqa: E402  (resolved via pk_yolo package)


# ---------------------------------------------------------------------------
# PK-YOLO backbone cfgs (identical to Backbone.__init__ in common.py)
# ---------------------------------------------------------------------------
_PKYOLO_CFGS: list[list] = [
    # k, t,  c,       SE, HS, s
    [3, 2,  64 * 2,  1,  0,  1],
    [3, 2,  64 * 2,  0,  0,  1],
    [3, 2,  64 * 2,  1,  0,  1],
    [3, 2,  64 * 2,  0,  0,  1],
    [3, 2,  64 * 2,  0,  0,  1],
    [3, 2, 128 * 2,  0,  0,  2],
    [3, 2, 128 * 2,  1,  0,  1],
    [3, 2, 128 * 2,  0,  0,  1],
    [3, 2, 128 * 2,  1,  0,  1],
    [3, 2, 128 * 2,  0,  0,  1],
    [3, 2, 128 * 2,  0,  0,  1],
    [3, 2, 256 * 2,  0,  1,  2],
    [3, 2, 256 * 2,  1,  1,  1],
    [3, 2, 256 * 2,  0,  1,  1],
    [3, 2, 256 * 2,  1,  1,  1],
    [3, 2, 256 * 2,  0,  1,  1],
    [3, 2, 256 * 2,  1,  1,  1],
    [3, 2, 256 * 2,  0,  1,  1],
    [3, 2, 256 * 2,  1,  1,  1],
    [3, 2, 256 * 2,  0,  1,  1],
    [3, 2, 256 * 2,  1,  1,  1],
    [3, 2, 256 * 2,  0,  1,  1],
    [3, 2, 256 * 2,  1,  1,  1],
    [3, 2, 256 * 2,  0,  1,  1],
    [3, 2, 256 * 2,  1,  1,  1],
    [3, 2, 256 * 2,  0,  1,  1],
    [3, 2, 256 * 2,  1,  1,  1],
    [3, 2, 256 * 2,  0,  1,  1],
    [3, 2, 256 * 2,  1,  1,  1],
    [3, 2, 256 * 2,  0,  1,  1],
    [3, 2, 256 * 2,  1,  1,  1],
    [3, 2, 256 * 2,  0,  1,  1],
    [3, 2, 256 * 2,  1,  1,  1],
    [3, 2, 256 * 2,  0,  1,  1],
    [3, 2, 256 * 2,  1,  1,  1],
    [3, 2, 256 * 2,  0,  1,  1],
    [3, 2, 256 * 2,  0,  1,  1],
    [3, 2, 512 * 2,  0,  1,  2],
    [3, 2, 512 * 2,  1,  1,  1],
    [3, 2, 512 * 2,  0,  1,  1],
    [3, 2, 512 * 2,  1,  1,  1],
    [3, 2, 512 * 2,  0,  1,  1],
]

# RepViT internal out_indices and their properties.
# RepViT.features = [patch_embed, patch_embed2, *RepViTBlocks(cfgs)]
# out_indices=[0,5,11,37,42] are set inside RepViT.__init__ automatically.
#   features[0]  → patch_embed  (3→64, stride 2)    c=64
#   features[5]  → cfgs[3]      (128→128, stride 4)  c=128
#   features[11] → cfgs[9]      (256→256, stride 8)  c=256
#   features[37] → cfgs[35]     (512→512, stride 16) c=512
#   features[42] → cfgs[40]     (1024→1024, stride 32) c=1024
_ALL_OUT_CHANNELS = (64, 128, 256, 512, 1024)


@MODELS.register_module()
class RepViTBackbone(BaseModule):
    """RepViT backbone (PK-YOLO) wrapped for MMDetection.

    Parameters
    ----------
    out_indices : tuple[int]
        Which of the 5 RepViT scale outputs to return.
        0 → stride 2  (64 ch)
        1 → stride 4  (128 ch)
        2 → stride 8  (256 ch)  ← P3
        3 → stride 16 (512 ch)  ← P4
        4 → stride 32 (1024 ch) ← P5
        Default: ``(2, 3, 4)`` gives P3/P4/P5 for a standard FPN.
    frozen_stages : int
        Freeze the first N stages (patch-embed layers).
        0  → freeze patch_embed only
        -1 → nothing frozen (default)
    init_cfg : dict | None
        Pretrained weight loading config accepted by ``BaseModule``.
        Example::
            init_cfg=dict(type='Pretrained',
                          checkpoint='path/to/repvit_weights.pth')
    """

    # exposed to callers that build the FPN
    out_channels_per_index: tuple[int, ...] = _ALL_OUT_CHANNELS

    def __init__(
        self,
        out_indices: tuple[int, ...] = (2, 3, 4),
        frozen_stages: int = -1,
        init_cfg=None,
    ):
        super().__init__(init_cfg=init_cfg)
        assert all(0 <= i <= 4 for i in out_indices), (
            "each element of out_indices must be in [0, 4]; "
            f"got {out_indices}"
        )
        self.out_indices = out_indices
        self.frozen_stages = frozen_stages

        # Build the underlying RepViT (sets .out_indices=[0,5,11,37,42] internally)
        self.backbone = RepViT(_PKYOLO_CFGS)

        self._freeze_stages()

    # ------------------------------------------------------------------
    def _freeze_stages(self) -> None:
        if self.frozen_stages < 0:
            return
        # features[0] = patch_embed, features[1] = patch_embed2
        for idx in range(min(self.frozen_stages + 1, 2)):
            layer = self.backbone.features[idx]
            layer.eval()
            for param in layer.parameters():
                param.requires_grad = False

    # ------------------------------------------------------------------
    def forward(self, x):
        """
        Returns
        -------
        tuple[Tensor]
            Selected feature maps ordered by ``out_indices``.
        """
        all_feats = self.backbone(x)  # list of 5 tensors
        return tuple(all_feats[i] for i in self.out_indices)

    # ------------------------------------------------------------------
    def train(self, mode: bool = True):
        super().train(mode)
        self._freeze_stages()
