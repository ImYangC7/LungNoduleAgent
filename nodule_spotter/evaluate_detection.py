"""Detection evaluation for the Nodule Spotter pipeline.

Runs MMDet inference -> Mask Clustering (-> optional Judging Panel)
over a directory of CT slices and compares results against ground-truth
masks, reporting per-image and aggregate IoU / Dice / Recall.

Basic usage (single model):
    python -m nodule_spotter.evaluate_detection \
        --images-dir beida_processed/images \
        --masks-dir beida_processed/masks \
        --config  nodule_spotter_run/beida-retinanet/beida-retinanet_r18_fpn_1x_coco.py \
        --weights nodule_spotter_run/beida-retinanet/best_coco_bbox_mAP_epoch_12.pth

MoE with two models:
    python -m nodule_spotter.evaluate_detection \
        --images-dir shenzhen_processed/images \
        --masks-dir  shenzhen_processed/masks \
        --config  nodule_spotter_run/shenzhen-retinanet/shenzhen-retinanet_r18_fpn_1x_coco.py \
        --config  nodule_spotter_run/shenzhen-faster-rcnn/shenzhen-faster-rcnn_r50_fpn_1x_coco.py \
        --config  nodule_spotter_run/shenzhen-dcnv2/shenzhen-faster-rcnn_r50_fpn_mdpool_1x_coco.py \
        --weights nodule_spotter_run/shenzhen-retinanet/best_coco_bbox_mAP_epoch_12.pth \
        --weights nodule_spotter_run/shenzhen-faster-rcnn/best_coco_bbox_mAP_epoch_12.pth \
        --weights nodule_spotter_run/shenzhen-dcnv2/best_coco_bbox_mAP_epoch_12.pth \
        --cluster-min-samples 2
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

_THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS.parent / "EasyAgent"))
sys.path.insert(0, str(_THIS.parent))

from nodule_spotter.clustering import MaskClusterer
from nodule_spotter.inference import MMDetInferencer
from nodule_spotter.moe import MixtureOfExperts
from nodule_spotter.pipeline import NoduleSpotter
from nodule_spotter.types import SpotterOutput

logger = logging.getLogger("nodule_spotter.eval")


@dataclass
class ImageMetrics:
    stem: str
    gt_area: int
    num_final_masks: int
    best_iou: float
    best_dice: float
    union_iou: float
    union_dice: float
    hit: bool
    num_candidates: int
    num_clusters: int

    def as_dict(self) -> dict:
        return {
            "stem": self.stem,
            "gt_area": self.gt_area,
            "num_final_masks": self.num_final_masks,
            "best_iou": round(self.best_iou, 4),
            "best_dice": round(self.best_dice, 4),
            "union_iou": round(self.union_iou, 4),
            "union_dice": round(self.union_dice, 4),
            "hit": self.hit,
            "num_candidates": self.num_candidates,
            "num_clusters": self.num_clusters,
        }


@dataclass
class AggregateMetrics:
    images: int = 0
    hits: int = 0
    gt_area_sum: int = 0
    best_iou_sum: float = 0.0
    union_iou_sum: float = 0.0
    best_dice_sum: float = 0.0
    union_dice_sum: float = 0.0
    empty_prediction: int = 0
    per_image: list = field(default_factory=list)

    def add(self, m: ImageMetrics) -> None:
        self.images += 1
        self.gt_area_sum += m.gt_area
        self.best_iou_sum += m.best_iou
        self.union_iou_sum += m.union_iou
        self.best_dice_sum += m.best_dice
        self.union_dice_sum += m.union_dice
        self.hits += int(m.hit)
        if m.num_final_masks == 0:
            self.empty_prediction += 1
        self.per_image.append(m)

    def as_dict(self, iou_threshold: float) -> dict:
        n = max(1, self.images)
        return {
            "iou_threshold": iou_threshold,
            "images": self.images,
            "hits": self.hits,
            "recall": round(self.hits / n, 4),
            "empty_prediction": self.empty_prediction,
            "mean_best_iou": round(self.best_iou_sum / n, 4),
            "mean_union_iou": round(self.union_iou_sum / n, 4),
            "mean_best_dice": round(self.best_dice_sum / n, 4),
            "mean_union_dice": round(self.union_dice_sum / n, 4),
        }


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a = a > 0
    b = b > 0
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return 0.0 if union == 0 else inter / union


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a = a > 0
    b = b > 0
    s = int(a.sum()) + int(b.sum())
    if s == 0:
        return 0.0
    return 2.0 * int(np.logical_and(a, b).sum()) / s


def build_inferencers(args: argparse.Namespace) -> list:
    configs = args.config or []
    weights = args.weights or []
    if not configs:
        raise SystemExit(
            "At least one --config must be provided.\n"
            "Example:\n"
            "  --config nodule_spotter_run/beida-retinanet/beida-retinanet_r18_fpn_1x_coco.py\n"
            "  --weights nodule_spotter_run/beida-retinanet/best_coco_bbox_mAP_epoch_12.pth"
        )
    if len(configs) != len(weights):
        raise SystemExit(
            f"--config has {len(configs)} entries but "
            f"--weights has {len(weights)} entries -- they must match."
        )
    return MMDetInferencer.from_lists(
        configs=configs,
        weights=weights,
        score_thr=args.score_thr,
        box_mode=args.box_mode,
        device=args.device,
        class_ids=args.class_ids,
    )


def load_grayscale(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("L"))


def load_binary_mask(path: Path) -> np.ndarray:
    arr = np.array(Image.open(path).convert("L"))
    return (arr > 0).astype(np.uint8)


def union_of(masks: list, shape: tuple) -> np.ndarray:
    if not masks:
        return np.zeros(shape, dtype=np.uint8)
    acc = np.zeros(shape, dtype=bool)
    for m in masks:
        acc |= (m > 0)
    return acc.astype(np.uint8)


def score_image(stem, gt_mask, output, iou_threshold):
    H, W = gt_mask.shape
    if output.final_masks:
        # With max_masks=1 there is at most one pred; keep max() for safety.
        best_iou_val  = max(iou(gt_mask, m)  for m in output.final_masks)
        best_dice_val = max(dice(gt_mask, m) for m in output.final_masks)
    else:
        best_iou_val = best_dice_val = 0.0
    # Single-mask inference: use the primary mask (not a multi-nodule union).
    if output.final_masks:
        primary = (output.final_masks[0] > 0).astype(np.uint8)
    else:
        primary = np.zeros((H, W), dtype=np.uint8)
    return ImageMetrics(
        stem=stem,
        gt_area=int(gt_mask.sum()),
        num_final_masks=len(output.final_masks),
        best_iou=best_iou_val,
        best_dice=best_dice_val,
        union_iou=iou(gt_mask, primary),
        union_dice=dice(gt_mask, primary),
        hit=best_iou_val >= iou_threshold,
        num_candidates=len(output.raw_candidates),
        num_clusters=len(output.judged),
    )


def resolve_image_stem(images_dir: Path, file_name: str) -> str | None:
    """Return on-disk stem for ``file_name``, case-insensitive."""
    exact = images_dir / file_name
    if exact.exists():
        return exact.stem
    lower_map = {
        p.name.lower(): p.stem
        for p in images_dir.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    }
    return lower_map.get(Path(file_name).name.lower())


def list_stems(args: argparse.Namespace, images_dir: Path) -> list[str]:
    """Image stems to evaluate — full dir, or restricted to a COCO split."""
    if args.coco_ann:
        data = json.loads(Path(args.coco_ann).read_text(encoding="utf-8"))
        stems = []
        missing = []
        for im in data["images"]:
            stem = resolve_image_stem(images_dir, im["file_name"])
            if stem is None:
                missing.append(im["file_name"])
            else:
                stems.append(stem)
        stems = sorted(set(stems))
        print(
            f"[coco] {args.coco_ann}: {len(data['images'])} listed, "
            f"{len(stems)} found on disk, {len(missing)} missing"
        )
        if missing and len(missing) <= 10:
            print(f"       missing: {missing}")
        return stems

    stems = sorted(
        p.stem for p in images_dir.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    return stems


async def run(args: argparse.Namespace) -> None:
    images_dir = Path(args.images_dir)
    masks_dir  = Path(args.masks_dir)
    out_dir    = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stems = list_stems(args, images_dir)
    if args.limit:
        stems = stems[: args.limit]

    inferencers = build_inferencers(args)
    print(f"Models ({len(inferencers)}):")
    for inf in inferencers:
        print(f"  {inf}")
        inf.warmup()

    spotter = NoduleSpotter(
        moe=MixtureOfExperts(
            inferencers,
            max_concurrency=args.max_concurrency,
            fail_fast=not args.allow_partial_experts,
        ),
        clusterer=MaskClusterer(
            eps=args.cluster_eps,
            min_samples=args.cluster_min_samples,
            min_unique_experts=args.cluster_min_unique_experts,
        ),
        panel=None,
        max_masks=args.max_masks,
    )

    agg = AggregateMetrics()
    t0  = time.time()

    for idx, stem in enumerate(stems):
        img_path = images_dir / f"{stem}.png"
        msk_path = masks_dir  / f"{stem}.png"
        if not msk_path.exists():
            logger.info("skipping %s -- no GT mask", stem)
            continue

        image   = load_grayscale(img_path)
        gt_mask = load_binary_mask(msk_path)
        if gt_mask.shape != image.shape:
            logger.warning(
                "shape mismatch %s: img %s vs mask %s -- skipping",
                stem, image.shape, gt_mask.shape,
            )
            continue

        output = await spotter.spot_slice(image, slice_idx=idx)
        m = score_image(stem, gt_mask, output, args.iou_threshold)
        agg.add(m)

        if args.save_predictions:
            if output.final_masks:
                pred = (output.final_masks[0] > 0).astype(np.uint8)
            else:
                pred = np.zeros(image.shape, dtype=np.uint8)
            # Same basename as the input image so stage-2 DAM inference can
            # point --masks-dir at this folder (PRED masks). At most one mask
            # per image (see NoduleSpotter.max_masks).
            Image.fromarray(pred * 255).save(out_dir / f"{stem}.png")

        if (idx + 1) % max(1, args.log_every) == 0 or idx == len(stems) - 1:
            running = agg.as_dict(args.iou_threshold)
            dt = time.time() - t0
            print(
                f"[{idx+1}/{len(stems)}] {stem} "
                f"best_iou={m.best_iou:.3f} dice={m.best_dice:.3f} "
                f"masks={m.num_final_masks} cands={m.num_candidates} "
                f"| recall={running['recall']:.3f} "
                f"mean_iou={running['mean_best_iou']:.3f} "
                f"elapsed={dt:.0f}s"
            )

    final = agg.as_dict(args.iou_threshold)
    print("\n" + "=" * 72)
    print("  DETECTION EVALUATION")
    print("=" * 72)
    for k, v in final.items():
        print(f"  {k:20s} {v}")

    report = {
        "args": {
            k: (str(v) if isinstance(v, Path) else v)
            for k, v in vars(args).items()
        },
        "aggregate": final,
        "per_image": [m.as_dict() for m in agg.per_image],
    }
    report_path = out_dir / "detection_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nReport saved: {report_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate MMDet nodule detection with clustering."
    )
    p.add_argument("--images-dir", required=True)
    p.add_argument("--masks-dir",  required=True,
                   help="GT masks (for IoU/Dice scoring).")
    p.add_argument("--out-dir",    default="./nodule_spotter_eval")
    p.add_argument(
        "--coco-ann",
        default=None,
        help="If set, only evaluate images listed in this COCO json "
             "(e.g. beida_coco/instances_test.json). Keeps stage-1 test "
             "aligned with stage-2/3 eval splits.",
    )

    p.add_argument(
        "--config", dest="config", action="append",
        metavar="CONFIG.PY",
        help="Model config .py file. Repeat for MoE.",
    )
    p.add_argument(
        "--weights", dest="weights", action="append",
        metavar="CHECKPOINT.PTH",
        help="Checkpoint .pth (same order as --config). Repeat for MoE.",
    )

    p.add_argument("--score-thr", type=float, default=0.3)
    p.add_argument(
        "--class-id",
        dest="class_ids",
        action="append",
        type=int,
        default=None,
        help="Accepted class ID. Repeat for multiple classes (default: 0).",
    )
    p.add_argument("--box-mode",  choices=("rect", "ellipse"), default="rect")
    p.add_argument("--device",    default="cuda:0")
    p.add_argument("--max-concurrency", type=int, default=1)
    p.add_argument(
        "--allow-partial-experts",
        action="store_true",
        help="Continue after an expert fails. Default is fail-fast.",
    )

    p.add_argument("--cluster-eps",         type=float, default=0.5)
    p.add_argument("--cluster-min-samples", type=int,   default=1)
    p.add_argument("--cluster-min-unique-experts", type=int, default=1)

    p.add_argument("--iou-threshold",    type=float, default=0.1)
    p.add_argument("--limit",            type=int,   default=None)
    p.add_argument("--log-every",        type=int,   default=10)
    p.add_argument("--save-predictions", action="store_true")
    p.add_argument(
        "--max-masks",
        type=int,
        default=1,
        help="Max accepted masks kept per image after clustering "
             "(default 1). Use 0 to keep all accepted clusters.",
    )

    args = p.parse_args()
    if args.class_ids is None:
        args.class_ids = [0]
    # 0 → unlimited (NoduleSpotter treats None/<=0 as no cap)
    if args.max_masks == 0:
        args.max_masks = None
    return args


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    asyncio.run(run(parse_args()))
