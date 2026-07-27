"""PKYOLODetector: wraps PK-YOLO's complete DetectionModel inside MMDetection.

Architecture (full PK-YOLO):
  Input image (RGB [0,1])
    └─ Backbone: RepViT (PK-YOLO, 5-scale outputs)
         └─ CBLinear / CBFuse routing (pretrained-knowledge branch)
              └─ RepNCSPELAN4 blocks + SPPELAN
                   └─ Dual PAN neck
                        └─ DualDDetect head (anchor-free, DFL regression)
                             Loss: TaskAligned + VFL/BCE + CIoU + DFL

Integration notes:
- Data preprocessor must normalize images
- BGR→RGB conversion is done by the data preprocessor (bgr_to_rgb=True)
- Targets are converted from MMDetection COCO format (xyxy pixel) to
  PK-YOLO format ([batch_idx, cls, cx, cy, w, h] normalized)
"""

from __future__ import annotations

import sys
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from mmengine.structures import InstanceData

from mmdet.registry import MODELS
from mmdet.structures import OptSampleList, SampleList

# ---------------------------------------------------------------------------
# Bootstrap the self-contained pk_yolo package so that its bare imports
# (e.g. ``from models.common import *``) resolve to our local copy.
# ---------------------------------------------------------------------------
# Importing the package runs its __init__.py, which inserts the pk_yolo dir
# into sys.path, making bare 'models.*' / 'utils.*' imports work.
import importlib
importlib.import_module("mmdet.models.pk_yolo")   # ensure __init__ has run

# Patch weight-init to tolerate a missing spark pretrain checkpoint.
from utils import torch_utils as _pk_torch_utils              # noqa: E402


def _safe_initialize_weights(model):
    counter = 0
    for i, m in enumerate(model.modules()):
        if i < counter:
            continue
        t = type(m)
        if t is nn.Conv2d:
            continue
        if t is nn.BatchNorm2d:
            m.eps = 1e-3
            m.momentum = 0.03
        elif t in [nn.Hardswish, nn.LeakyReLU, nn.ReLU, nn.ReLU6, nn.SiLU]:
            m.inplace = True


_pk_torch_utils.initialize_weights = _safe_initialize_weights

# Local PK-YOLO imports (resolved via pk_yolo/__init__.py sys.path injection)
from models.yolo import DetectionModel                        # noqa: E402
from utils.loss_tal_dual import ComputeLoss                   # noqa: E402
from utils.general import non_max_suppression                 # noqa: E402

# PK-YOLO model architecture — inlined from models/detect/pk-yolo.yaml
# (no yaml file needed at runtime)
_PK_YOLO_CFG: dict = {
    'nc': 2,
    'depth_multiple': 1.0,
    'width_multiple': 1.0,
    'anchors': 3,
    'backbone': [
        [-1, 1, 'Silence', []],
        [-1, 1, 'Backbone', []],
        [1, 1, 'Down0', [64]],
        [1, 1, 'Down1', [128]],
        [1, 1, 'Down2', [256]],
        [1, 1, 'Down3', [512]],
        [1, 1, 'Down4', [1024]],
        [2, 1, 'CBLinear', [[64]]],
        [3, 1, 'CBLinear', [[64, 128]]],
        [4, 1, 'CBLinear', [[64, 128, 256]]],
        [5, 1, 'CBLinear', [[64, 128, 256, 512]]],
        [6, 1, 'CBLinear', [[64, 128, 256, 512, 1024]]],
        [0, 1, 'Conv', [64, 3, 2]],
        [[7, 8, 9, 10, 11, -1], 1, 'CBFuse', [[0, 0, 0, 0, 0]]],
        [-1, 1, 'Conv', [128, 3, 2]],
        [[8, 9, 10, 11, -1], 1, 'CBFuse', [[1, 1, 1, 1]]],
        [-1, 1, 'RepNCSPELAN4', [256, 128, 64, 2]],
        [-1, 1, 'ADown', [256]],
        [[9, 10, 11, -1], 1, 'CBFuse', [[2, 2, 2]]],
        [-1, 1, 'RepNCSPELAN4', [512, 256, 128, 2]],
        [-1, 1, 'ADown', [512]],
        [[10, 11, -1], 1, 'CBFuse', [[3, 3]]],
        [-1, 1, 'RepNCSPELAN4', [1024, 512, 256, 2]],
        [-1, 1, 'ADown', [1024]],
        [[11, -1], 1, 'CBFuse', [[4]]],
        [-1, 1, 'RepNCSPELAN4', [1024, 512, 256, 2]],
    ],
    'head': [
        [6, 1, 'SPPELAN', [512, 256]],
        [-1, 1, 'nn.Upsample', [None, 2, 'nearest']],
        [[-1, 5], 1, 'Concat', [1]],
        [-1, 1, 'RepNCSPELAN4', [512, 512, 256, 2]],
        [-1, 1, 'nn.Upsample', [None, 2, 'nearest']],
        [[-1, 4], 1, 'Concat', [1]],
        [-1, 1, 'RepNCSPELAN4', [256, 256, 128, 2]],
        [25, 1, 'SPPELAN', [512, 256]],
        [-1, 1, 'nn.Upsample', [None, 2, 'nearest']],
        [[-1, 22], 1, 'Concat', [1]],
        [-1, 1, 'RepNCSPELAN4', [512, 512, 256, 2]],
        [-1, 1, 'nn.Upsample', [None, 2, 'nearest']],
        [[-1, 19], 1, 'Concat', [1]],
        [-1, 1, 'RepNCSPELAN4', [256, 256, 128, 2]],
        [-1, 1, 'ADown', [256]],
        [[-1, 36], 1, 'Concat', [1]],
        [-1, 1, 'RepNCSPELAN4', [512, 512, 256, 2]],
        [-1, 1, 'ADown', [512]],
        [[-1, 33], 1, 'Concat', [1]],
        [-1, 1, 'RepNCSPELAN4', [512, 1024, 512, 2]],
        [[32, 29, 26, 39, 42, 45], 1, 'DualDDetect', ['nc']],
    ],
}

# Default hyperparameters (from data/hyps/hyp.scratch-high.yaml)
_DEFAULT_HYP = dict(
    box=7.5,
    cls=0.5,
    dfl=1.5,
    cls_pw=1.0,
    obj_pw=1.0,
    fl_gamma=0.0,
    label_smoothing=0.0,
    anchor_t=5.0,
)


# ---------------------------------------------------------------------------
# BaseDetector-compatible wrapper
# ---------------------------------------------------------------------------
from mmdet.models.detectors.base import BaseDetector  # noqa: E402


@MODELS.register_module()
class PKYOLODetector(BaseDetector):
    """Full PK-YOLO detector wrapped for MMDetection's training pipeline.

    Parameters
    ----------
    num_classes : int
        Number of detection classes. Default: 1 (nodule).
    yaml_cfg : str
        Path to PK-YOLO model YAML.  Defaults to the bundled pk-yolo.yaml.
    hyp : dict, optional
        Hyperparameter overrides.  Missing keys fall back to ``_DEFAULT_HYP``.
    conf_thr : float
        Confidence threshold for NMS (applied during predict).
    iou_thr : float
        IoU threshold for NMS.
    max_det : int
        Maximum number of detections per image.
    data_preprocessor : dict, optional
        MMDetection data preprocessor config.
        **Must** use ``mean=[0,0,0], std=[255,255,255], bgr_to_rgb=True`` so
        that the model receives RGB images in [0, 1] range, matching PK-YOLO.
    init_cfg : dict, optional
        Pretrained weight loading config (MMEngine BaseModule format).
    """

    def __init__(
        self,
        num_classes: int = 1,
        yaml_cfg=None,
        hyp: Optional[dict] = None,
        conf_thr: float = 0.001,
        iou_thr: float = 0.65,
        max_det: int = 300,
        train_cfg: Optional[dict] = None,
        test_cfg: Optional[dict] = None,
        data_preprocessor: Optional[dict] = None,
        init_cfg=None,
    ):
        super().__init__(
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg,
        )
        self.num_classes = num_classes
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

        # test_cfg overrides top-level conf_thr / iou_thr / max_det
        if test_cfg is not None:
            conf_thr = test_cfg.get('score_thr', conf_thr)
            iou_thr = test_cfg.get('nms', {}).get('iou_threshold', iou_thr)
            max_det = test_cfg.get('max_per_img', max_det)

        self.conf_thr = conf_thr
        self.iou_thr = iou_thr
        self.max_det = max_det

        # ---- Build PK-YOLO DetectionModel --------------------------------
        cfg = yaml_cfg if yaml_cfg is not None else _PK_YOLO_CFG
        self.pk_model = DetectionModel(cfg, nc=num_classes)

        # Attach hyperparameters (required by ComputeLoss.__init__)
        merged_hyp = dict(_DEFAULT_HYP)
        if hyp:
            merged_hyp.update(hyp)
        self.pk_model.hyp = merged_hyp

        # ---- Build loss --------------------------------------------------
        self.compute_loss = ComputeLoss(self.pk_model)
        self._loss_device = next(self.pk_model.parameters()).device

    # ------------------------------------------------------------------
    # Required BaseDetector abstract methods
    # ------------------------------------------------------------------

    def extract_feat(self, batch_inputs: torch.Tensor):
        """Run backbone only (for feature visualization / compatibility)."""
        # PK-YOLO's model is a unified graph; we return the full forward output
        return self.pk_model(batch_inputs)

    def _forward(
        self,
        batch_inputs: torch.Tensor,
        batch_data_samples: OptSampleList = None,
    ):
        """Raw network forward (no loss, no post-processing)."""
        return self.pk_model(batch_inputs)

    def loss(
        self,
        batch_inputs: torch.Tensor,
        batch_data_samples: SampleList,
    ) -> Dict[str, torch.Tensor]:
        """Compute PK-YOLO's dual-branch loss.

        Converts MMDetection's ``DetDataSample`` GT annotations into PK-YOLO's
        target tensor format ``[batch_idx, cls, cx, cy, w, h]`` (normalised).
        """
        targets = self._build_targets(batch_inputs, batch_data_samples)

        # Rebuild PK-YOLO loss helper each step to keep its internal cached
        # tensors (e.g. proj, assigner buffers) on the current model device.
        # This avoids CPU/CUDA mismatches under MMEngine's device wrapping.
        self.compute_loss = ComputeLoss(self.pk_model)
        self._loss_device = batch_inputs.device

        # Forward in training mode → returns [d1, d2] (two feature-map lists)
        self.pk_model.train()
        pred = self.pk_model(batch_inputs)

        # ComputeLoss returns (total_loss * bs, loss_items[box, cls, dfl])
        # total_loss has gradients; loss_items is detached (logging only)
        total_loss, loss_items = self.compute_loss(pred, targets)

        # Normalise by batch size so the scale matches MMDetection convention
        bs = batch_inputs.shape[0]
        return {
            # Gradient-carrying scalar — mmengine sums all 'loss*' keys
            "loss": total_loss / bs,
            # Detached component scalars for log monitoring (no 'loss' prefix
            # → not summed, just displayed in the training log)
            "box": loss_items[0],
            "cls": loss_items[1],
            "dfl": loss_items[2],
        }

    def predict(
        self,
        batch_inputs: torch.Tensor,
        batch_data_samples: SampleList,
        rescale: bool = True,
    ) -> SampleList:
        """Run inference and return ``DetDataSample`` list with predictions."""
        self.pk_model.eval()
        with torch.no_grad():
            # Eval mode: returns (y, [d1, d2])
            # y = [pred_aux, pred_main], each (N, 4+nc, sum_HW)
            out = self.pk_model(batch_inputs)
            if isinstance(out, (list, tuple)):
                preds = out[0]   # y
            else:
                preds = out

            # Use main-branch predictions (index 1)
            if isinstance(preds, (list, tuple)):
                preds = preds[1]   # main branch: (N, 4+nc, sum_HW)

        # NMS → list[N] of (K, 6) tensors: [x1, y1, x2, y2, conf, cls]
        nms_results = non_max_suppression(
            preds,
            conf_thres=self.conf_thr,
            iou_thres=self.iou_thr,
            multi_label=True,
            max_det=self.max_det,
        )

        return self._to_data_samples(nms_results, batch_data_samples, rescale)

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------

    def _build_targets(
        self,
        batch_inputs: torch.Tensor,
        batch_data_samples: SampleList,
    ) -> torch.Tensor:
        """Convert MMDetection GT annotations to PK-YOLO target format.

        Returns
        -------
        targets : Tensor, shape (M, 6)
            Each row: [batch_idx, class_id, cx, cy, w, h] (all normalised).
        """
        device = batch_inputs.device
        img_h = batch_inputs.shape[2]
        img_w = batch_inputs.shape[3]

        rows: List[torch.Tensor] = []
        for i, ds in enumerate(batch_data_samples):
            gt_bboxes = ds.gt_instances.bboxes.to(device)   # (N, 4) xyxy
            gt_labels = ds.gt_instances.labels.to(device)   # (N,)
            if len(gt_bboxes) == 0:
                continue

            # xyxy pixel → cxcywh normalised
            cx = (gt_bboxes[:, 0] + gt_bboxes[:, 2]) * 0.5 / img_w
            cy = (gt_bboxes[:, 1] + gt_bboxes[:, 3]) * 0.5 / img_h
            bw = (gt_bboxes[:, 2] - gt_bboxes[:, 0]) / img_w
            bh = (gt_bboxes[:, 3] - gt_bboxes[:, 1]) / img_h

            batch_idx = torch.full(
                (len(gt_bboxes),), i, dtype=torch.float32, device=device
            )
            rows.append(
                torch.stack(
                    [batch_idx, gt_labels.float(), cx, cy, bw, bh], dim=1
                )
            )

        if rows:
            return torch.cat(rows, dim=0)
        return torch.zeros((0, 6), dtype=torch.float32, device=device)

    def _to_data_samples(
        self,
        nms_results: List[torch.Tensor],
        batch_data_samples: SampleList,
        rescale: bool,
    ) -> SampleList:
        """Convert NMS output to MMDetection ``DetDataSample`` objects."""
        for result, ds in zip(nms_results, batch_data_samples):
            pred_instances = InstanceData()

            if result.shape[0] == 0:
                pred_instances.bboxes = result.new_zeros((0, 4))
                pred_instances.scores = result.new_zeros(0)
                pred_instances.labels = result.new_zeros(0, dtype=torch.long)
            else:
                bboxes = result[:, :4]   # xyxy, in padded-image coords
                scores = result[:, 4]
                labels = result[:, 5].long()

                if rescale:
                    # scale_factor is (scale_w, scale_h) set by Resize transform
                    scale_factor = ds.metainfo.get("scale_factor", None)
                    if scale_factor is not None:
                        if not isinstance(scale_factor, torch.Tensor):
                            scale_factor = bboxes.new_tensor(scale_factor)
                        # Broadcast to [sw, sh, sw, sh] for x1y1x2y2
                        if scale_factor.numel() == 2:
                            sf = scale_factor.repeat(2)
                        else:
                            sf = scale_factor
                        bboxes = bboxes / sf

                pred_instances.bboxes = bboxes
                pred_instances.scores = scores
                pred_instances.labels = labels

            ds.pred_instances = pred_instances

        return batch_data_samples
