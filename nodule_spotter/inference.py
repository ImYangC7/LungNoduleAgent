"""MMDetection adapter for the backend-independent Nodule Spotter API.

This module intentionally supports local MMDetection config/checkpoint pairs
only. Public artifact resolution is kept separate from the core abstraction
and is added by the release integration.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal, Sequence

import numpy as np

from nodule_spotter.detectors.base import BaseDetector, DetectorProposal

logger = logging.getLogger(__name__)

BoxMode = Literal["rect", "ellipse"]


class MMDetInferencer(BaseDetector):
    """Adapt an MMDetection model to :class:`BaseDetector`.

    Model loading remains lazy: constructing this adapter never imports
    MMDetection or reads the checkpoint. The first call to :meth:`warmup` or
    :meth:`detect` loads the local config/checkpoint pair.
    """

    def __init__(
        self,
        config_path: str,
        checkpoint_path: str,
        name: str | None = None,
        score_thr: float = 0.3,
        box_mode: BoxMode = "ellipse",
        device: str = "cuda:0",
        class_ids: Sequence[int] | None = (0,),
    ):
        if not config_path or not checkpoint_path:
            raise ValueError(
                "config_path and checkpoint_path are both required."
            )
        if box_mode not in {"rect", "ellipse"}:
            raise ValueError("box_mode must be 'rect' or 'ellipse'")
        if score_thr < 0:
            raise ValueError("score_thr must be >= 0")

        self.config_path = str(config_path)
        self.checkpoint_path = str(checkpoint_path)
        self.name = name or Path(self.config_path).stem
        self.score_thr = float(score_thr)
        self.box_mode = box_mode
        self.device = device
        self.class_ids = (
            None if class_ids is None else tuple(int(value) for value in class_ids)
        )
        self._model = None

    @classmethod
    def from_lists(
        cls,
        configs: list[str],
        checkpoints: list[str],
        **kwargs,
    ) -> list["MMDetInferencer"]:
        """Create one adapter for each config/checkpoint pair."""
        if len(configs) != len(checkpoints):
            raise ValueError(
                "configs and checkpoints must contain the same number of items"
            )
        return [
            cls(config_path=config, checkpoint_path=checkpoint, **kwargs)
            for config, checkpoint in zip(configs, checkpoints)
        ]

    def warmup(self) -> None:
        """Load the configured model into memory."""
        init_detector, _ = _load_mmdet_apis()
        logger.info(
            "loading %s config=%s checkpoint=%s device=%s",
            self.name,
            self.config_path,
            self.checkpoint_path,
            self.device,
        )
        self._model = init_detector(
            self.config_path,
            self.checkpoint_path,
            device=self.device,
        )

    def detect(self, slice_image: np.ndarray) -> list[DetectorProposal]:
        """Run one CT slice and return framework-independent proposals."""
        if self._model is None:
            self.warmup()

        _, inference_detector = _load_mmdet_apis()
        rgb = _to_rgb_uint8(slice_image)
        height, width = rgb.shape[:2]
        result = inference_detector(self._model, rgb)
        return parse_mmdet_result(
            result,
            height=height,
            width=width,
            score_thr=self.score_thr,
            box_mode=self.box_mode,
            class_ids=self.class_ids,
        )

    def __repr__(self) -> str:
        return (
            f"MMDetInferencer(name={self.name!r}, "
            f"config={Path(self.config_path).name!r}, "
            f"score_thr={self.score_thr}, device={self.device!r})"
        )


def _load_mmdet_apis():
    """Import the official MMDetection inference APIs only when required."""
    try:
        from mmdet.apis import inference_detector, init_detector
    except ImportError as exc:
        raise ImportError(
            "MMDetInferencer requires an installed MMDetection environment."
        ) from exc
    return init_detector, inference_detector


def parse_mmdet_result(
    result,
    *,
    height: int,
    width: int,
    score_thr: float,
    box_mode: BoxMode,
    class_ids: Sequence[int] | None = (0,),
) -> list[DetectorProposal]:
    """Convert an MMDetection ``DetDataSample`` without loading a model."""
    pred = getattr(result, "pred_instances", None)
    if pred is None:
        logger.warning(
            "MMDetection result has no pred_instances (type=%s)",
            type(result),
        )
        return []

    scores = _to_numpy(pred.scores)
    bboxes = _to_numpy(pred.bboxes)
    labels = _to_numpy(pred.labels) if hasattr(pred, "labels") else None
    allowed = None if class_ids is None else frozenset(int(v) for v in class_ids)
    if allowed is not None and labels is None:
        raise ValueError(
            "MMDetection result has no labels, but class_ids filtering is enabled."
        )

    segmentation_masks = None
    if getattr(pred, "masks", None) is not None:
        segmentation_masks = _to_numpy(pred.masks)

    proposals: list[DetectorProposal] = []
    for index, (score, box) in enumerate(zip(scores, bboxes)):
        score_value = float(score)
        if score_value < score_thr:
            continue

        label = int(labels[index]) if labels is not None else None
        if allowed is not None and label not in allowed:
            continue

        bbox = tuple(float(value) for value in box)
        if segmentation_masks is not None and index < len(segmentation_masks):
            mask = (segmentation_masks[index] > 0).astype(np.uint8)
            if mask.shape != (height, width):
                mask = _resize_mask(mask, height, width)
        else:
            mask = box_to_mask(
                *bbox,
                height=height,
                width=width,
                mode=box_mode,
            )
        if not np.any(mask):
            continue

        proposals.append(
            DetectorProposal(
                mask=mask,
                confidence=score_value,
                label=label,
                bbox=bbox,
                meta={"backend": "mmdet"},
            )
        )
    return proposals


def _to_numpy(value) -> np.ndarray:
    if hasattr(value, "to_ndarray"):
        return np.asarray(value.to_ndarray())
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        return value.numpy()
    return np.asarray(value)


def _to_rgb_uint8(slice_image: np.ndarray) -> np.ndarray:
    """Convert a grayscale CT slice to the RGB uint8 form MMDet expects."""
    array = np.asarray(slice_image)
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim == 3 and array.shape[-1] == 3:
        return array if array.dtype == np.uint8 else array.astype(np.uint8)
    if array.ndim != 2:
        raise ValueError(f"expected 2D slice, got shape {array.shape}")

    if array.dtype != np.uint8:
        low, high = float(array.min()), float(array.max())
        if high - low < 1e-6:
            array = np.zeros_like(array, dtype=np.uint8)
        else:
            array = (
                (array - low) / (high - low) * 255.0
            ).clip(0, 255).astype(np.uint8)
    return np.stack([array, array, array], axis=-1)


def box_to_mask(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    height: int,
    width: int,
    mode: BoxMode = "ellipse",
) -> np.ndarray:
    """Rasterize a clipped rectangle or its inscribed ellipse."""
    if mode not in {"rect", "ellipse"}:
        raise ValueError("mode must be 'rect' or 'ellipse'")
    left = int(max(0, np.floor(x1)))
    top = int(max(0, np.floor(y1)))
    right = int(min(width, np.ceil(x2)))
    bottom = int(min(height, np.ceil(y2)))
    mask = np.zeros((height, width), dtype=np.uint8)
    if right <= left or bottom <= top:
        return mask
    if mode == "rect":
        mask[top:bottom, left:right] = 1
        return mask

    center_y = 0.5 * (top + bottom)
    center_x = 0.5 * (left + right)
    radius_y = 0.5 * (bottom - top)
    radius_x = 0.5 * (right - left)
    yy, xx = np.ogrid[:height, :width]
    mask[
        ((yy - center_y) / radius_y) ** 2
        + ((xx - center_x) / radius_x) ** 2
        <= 1.0
    ] = 1
    return mask


def _resize_mask(mask: np.ndarray, height: int, width: int) -> np.ndarray:
    from PIL import Image

    image = Image.fromarray((mask > 0).astype(np.uint8) * 255)
    resized = image.resize((width, height), resample=Image.NEAREST)
    return (np.asarray(resized) > 0).astype(np.uint8)
