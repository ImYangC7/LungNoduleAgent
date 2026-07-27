"""Direct MMDet model inference — no registry, no abstract base class.

This replaces the entire ``detectors/`` package with a single, concrete
class.  Pass any config + checkpoint produced by the ``nodule_spotter``
training pipeline and it will work.

Typical usage
-------------
::

    inferencer = MMDetInferencer(
        config_path="nodule_spotter_run/beida-retinanet/beida-retinanet_r18_fpn_1x_coco.py",
        checkpoint_path="nodule_spotter_run/beida-retinanet/best_coco_bbox_mAP_epoch_22.pth",
        score_thr=0.3,
        device="cuda:0",
        name="retinanet",
    )
    inferencer.warmup()
    proposals = inferencer.detect(slice_image)   # list[DetectorProposal]

Multiple models for MoE
-----------------------
::

    inferencers = MMDetInferencer.from_lists(
        configs=["retinanet.py", "faster_rcnn.py"],
        weights=["retinanet.pth", "faster_rcnn.pth"],
        score_thr=0.3,
    )
"""
from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

logger = logging.getLogger(__name__)

# Ensure nodule_spotter's own mmdet copy is importable
_NS_ROOT = Path(__file__).resolve().parent.parent   # lnagent/
if str(_NS_ROOT) not in sys.path:
    sys.path.insert(0, str(_NS_ROOT))


# ── Proposal dataclass ────────────────────────────────────────────────

@dataclass
class DetectorProposal:
    """One binary mask candidate from a single model."""
    mask: np.ndarray         # 2-D uint8 array, values in {0, 1}
    confidence: float = 1.0  # detector score in [0, 1]


# ── Inferencer ───────────────────────────────────────────────────────

class MMDetInferencer:
    """Thin adapter around any MMDetection model checkpoint.

    Parameters
    ----------
    config_path :
        Path to the MMDet ``.py`` config (same file used during training).
    checkpoint_path :
        Path to the ``.pth`` checkpoint file.
    name :
        Short label used in log messages and ``MaskCandidate.source``.
        Defaults to the config file stem.
    score_thr :
        Keep only detections with score >= this value.
    box_mode :
        How to rasterise bounding boxes to binary masks when the model
        produces boxes only (no per-pixel masks):
        ``"rect"`` fills the entire box; ``"ellipse"`` inscribes an
        ellipse inside the box.
    device :
        PyTorch device string, e.g. ``"cuda:0"`` or ``"cpu"``.
    """

    def __init__(
        self,
        config_path: str,
        checkpoint_path: str,
        name: str | None = None,
        score_thr: float = 0.3,
        box_mode: Literal["rect", "ellipse"] = "rect",
        device: str = "cuda:0",
    ):
        self.config_path = str(config_path)
        self.checkpoint_path = str(checkpoint_path)
        self.name = name or Path(config_path).stem
        self.score_thr = score_thr
        self.box_mode = box_mode
        self.device = device
        self._model = None

    # ── Factory ──────────────────────────────────────────────────────

    @classmethod
    def from_lists(
        cls,
        configs: list[str],
        weights: list[str],
        score_thr: float = 0.3,
        box_mode: Literal["rect", "ellipse"] = "rect",
        device: str = "cuda:0",
    ) -> list["MMDetInferencer"]:
        """Create one inferencer per (config, weights) pair."""
        if len(configs) != len(weights):
            raise ValueError(
                f"--mmdet-config has {len(configs)} entries but "
                f"--mmdet-weights has {len(weights)} entries."
            )
        return [
            cls(
                config_path=cfg,
                checkpoint_path=wgt,
                score_thr=score_thr,
                box_mode=box_mode,
                device=device,
            )
            for cfg, wgt in zip(configs, weights)
        ]

    # ── Lifecycle ────────────────────────────────────────────────────

    def warmup(self) -> None:
        """Load model + weights into device memory (called once before inference)."""
        init_detector, _ = _load_mmdet_apis()
        logger.info(
            "loading %s  config=%s  checkpoint=%s  device=%s",
            self.name, self.config_path, self.checkpoint_path, self.device,
        )
        self._model = init_detector(
            self.config_path,
            self.checkpoint_path,
            device=self.device,
        )
        logger.info("%s ready", self.name)

    # ── Detection ───────────────────────────────────────────────────

    def detect(self, slice_image: np.ndarray) -> list[DetectorProposal]:
        """Run model on one CT slice; return binary mask proposals.

        Parameters
        ----------
        slice_image :
            2-D float or uint8 numpy array (single grayscale CT slice).

        Returns
        -------
        list[DetectorProposal]
            May be empty if no detections exceed *score_thr*.
        """
        if self._model is None:
            self.warmup()

        _, inference_detector = _load_mmdet_apis()
        rgb = _to_rgb_uint8(slice_image)
        H, W = rgb.shape[:2]

        result = inference_detector(self._model, rgb)
        return _parse_result(result, H, W, self.score_thr, self.box_mode)

    def __repr__(self) -> str:
        return (
            f"MMDetInferencer(name={self.name!r}, "
            f"config={Path(self.config_path).name}, "
            f"score_thr={self.score_thr}, device={self.device!r})"
        )


# ── MMDet API loader ─────────────────────────────────────────────────

def _load_mmdet_apis():
    """Ensure the local ``nodule_spotter/mmdet/`` package is importable as
    ``mmdet`` and return ``(init_detector, inference_detector)``."""
    # Add nodule_spotter/ to sys.path so ``import mmdet`` resolves to
    # the local copy at nodule_spotter/mmdet/ rather than a system install.
    _ns_pkg_dir = str(Path(__file__).resolve().parent)   # …/nodule_spotter/
    if _ns_pkg_dir not in sys.path:
        sys.path.insert(0, _ns_pkg_dir)
    from mmdet.apis import init_detector, inference_detector
    return init_detector, inference_detector


# ── Result parsing ────────────────────────────────────────────────────

def _parse_result(
    result,
    H: int,
    W: int,
    score_thr: float,
    box_mode: str,
) -> list[DetectorProposal]:
    """Convert an MMDet ``DetDataSample`` to a list of :class:`DetectorProposal`."""
    proposals: list[DetectorProposal] = []

    try:
        pred = result.pred_instances
    except AttributeError:
        logger.warning("MMDet result has no pred_instances (type=%s)", type(result))
        return proposals

    scores = _to_numpy(pred.scores)   # (N,)
    bboxes = _to_numpy(pred.bboxes)   # (N, 4) xyxy

    seg_masks = None
    if hasattr(pred, "masks") and pred.masks is not None:
        try:
            seg_masks = _to_numpy(pred.masks)  # (N, H, W) bool or uint8
        except Exception:  # noqa: BLE001
            seg_masks = None

    for i, (score, box) in enumerate(zip(scores, bboxes)):
        if float(score) < score_thr:
            continue
        if seg_masks is not None and i < len(seg_masks):
            m = (seg_masks[i] > 0).astype(np.uint8)
            if m.shape != (H, W):
                m = _resize_mask(m, H, W)
        else:
            x1, y1, x2, y2 = box
            m = _box_to_mask(
                float(x1), float(y1), float(x2), float(y2), H, W, box_mode
            )
        if m.sum() == 0:
            continue
        proposals.append(DetectorProposal(mask=m, confidence=float(score)))

    return proposals


# ── Image helpers ─────────────────────────────────────────────────────

def _to_numpy(tensor) -> np.ndarray:
    if hasattr(tensor, "cpu"):
        return tensor.cpu().numpy()
    return np.asarray(tensor)


def _to_rgb_uint8(arr: np.ndarray) -> np.ndarray:
    """Coerce a 2-D float/uint8 CT slice to a (H, W, 3) uint8 image."""
    arr = np.asarray(arr)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim == 3 and arr.shape[-1] == 3:
        return arr if arr.dtype == np.uint8 else arr.astype(np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"expected 2D slice, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        lo, hi = float(arr.min()), float(arr.max())
        if hi - lo < 1e-6:
            arr = np.zeros_like(arr, dtype=np.uint8)
        else:
            arr = ((arr - lo) / (hi - lo) * 255.0).clip(0, 255).astype(np.uint8)
    return np.stack([arr, arr, arr], axis=-1)


def _box_to_mask(
    x1: float, y1: float, x2: float, y2: float,
    H: int, W: int,
    mode: str = "rect",
) -> np.ndarray:
    xi1 = int(max(0, np.floor(x1)))
    yi1 = int(max(0, np.floor(y1)))
    xi2 = int(min(W, np.ceil(x2)))
    yi2 = int(min(H, np.ceil(y2)))
    if xi2 <= xi1 or yi2 <= yi1:
        return np.zeros((H, W), dtype=np.uint8)

    mask = np.zeros((H, W), dtype=np.uint8)
    if mode == "rect":
        mask[yi1:yi2, xi1:xi2] = 1
        return mask

    # Inscribed ellipse
    cy, cx = 0.5 * (yi1 + yi2), 0.5 * (xi1 + xi2)
    ry, rx = 0.5 * (yi2 - yi1), 0.5 * (xi2 - xi1)
    if rx <= 0 or ry <= 0:
        return mask
    yy, xx = np.ogrid[:H, :W]
    mask[((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0] = 1
    return mask


def _resize_mask(mask: np.ndarray, H: int, W: int) -> np.ndarray:
    from PIL import Image
    m = (mask > 0).astype(np.uint8) * 255
    pil = Image.fromarray(m, mode="L").resize((W, H), resample=Image.NEAREST)
    return (np.array(pil) > 0).astype(np.uint8)
