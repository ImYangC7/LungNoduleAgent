"""Build COCO detection JSONs with label-stratified train/val/test splits.

Default ratios (sum to 1.0)::

    train 0.64 / val 0.16 / test 0.20

When ``--labels`` points at ``lung_class.xlsx`` (columns ``num``, ``class``),
each AIS/MIA/IAC stratum is split with the same ratios so class proportions
match across splits. Images without a GT label form an ``UNKNOWN`` stratum.

Usage::

    python process/prepare_coco.py \\
        --images shenzhen_processed/images \\
        --masks  shenzhen_processed/masks \\
        --labels shenzhen_processed/lung_class.xlsx \\
        --out    shenzhen_coco \\
        --test-ratio 0.2 --val-ratio 0.16 --seed 42
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from skimage import measure

_PROCESS_DIR = Path(__file__).resolve().parent
if str(_PROCESS_DIR) not in sys.path:
    sys.path.insert(0, str(_PROCESS_DIR))

from stratified_split import (  # noqa: E402
    label_histogram,
    load_label_map,
    report_split_balance,
    stratified_split,
)


def mask_to_boxes(mask, min_area=1):
    boxes = []
    segmentations = []
    labeled = measure.label(mask, connectivity=1)
    for region in measure.regionprops(labeled):
        if region.area < min_area:
            continue
        minr, minc, maxr, maxc = region.bbox
        boxes.append([minc, minr, maxc, maxr])  # x1, y1, x2, y2
        segmentations.append([])
    return boxes, segmentations


def save_coco(images, annotations, categories, out_json, description: str):
    coco = {
        "info": {"description": description, "version": "1.0"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }
    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(coco, f, indent=2, ensure_ascii=False)
    print(
        f"Saved COCO json: {out_json}, "
        f"images: {len(images)}, annots: {len(annotations)}"
    )


def build_split_samples(
    images_dir: Path,
    masks_dir: Path,
    label_map: dict[str, str],
    *,
    test_ratio: float,
    val_ratio: float,
    seed: int,
):
    samples = []
    labels = []
    for img_file in sorted(images_dir.iterdir()):
        if img_file.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        mask_file = masks_dir / img_file.name
        if not mask_file.exists():
            alt = masks_dir / img_file.name.lower()
            if alt.exists():
                mask_file = alt
            else:
                continue
        samples.append((img_file, mask_file))
        labels.append(label_map.get(img_file.stem.lower(), "UNKNOWN"))

    print(f"[collect] {len(samples)} image/mask pairs")
    print(f"[labels ] {label_histogram(labels)}")

    splits = stratified_split(
        samples,
        labels,
        test_ratio=test_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )
    split_labs = {
        name: [label_map.get(img.stem.lower(), "UNKNOWN") for img, _ in rows]
        for name, rows in splits.items()
    }
    print("[balance]")
    print(report_split_balance(split_labs))
    return splits


def emit_coco_for_split(
    split_samples,
    out_json: Path,
    *,
    min_area: int,
    description: str,
):
    categories = [{"id": 1, "name": "nodule", "supercategory": "lesion"}]
    images = []
    annotations = []
    img_id = 1
    ann_id = 1
    for img_file, mask_file in split_samples:
        img = Image.open(img_file)
        w, h = img.size
        images.append(
            {
                "id": img_id,
                "file_name": img_file.name,
                "width": w,
                "height": h,
            }
        )
        mask = np.array(Image.open(mask_file).convert("L"))
        mask_bin = (mask > 0).astype(np.uint8)
        boxes, segmentations = mask_to_boxes(mask_bin, min_area=min_area)
        for box, segs in zip(boxes, segmentations):
            x1, y1, x2, y2 = box
            bbox = [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
            area = float((x2 - x1) * (y2 - y1))
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": 1,
                    "segmentation": segs,
                    "area": area,
                    "bbox": bbox,
                    "iscrowd": 0,
                }
            )
            ann_id += 1
        img_id += 1
    save_coco(images, annotations, categories, out_json, description)


def main(
    images_dir,
    masks_dir,
    out_dir,
    labels_xlsx=None,
    min_area=1,
    test_ratio=0.2,
    val_ratio=0.16,
    seed=42,
):
    images_dir = Path(images_dir)
    masks_dir = Path(masks_dir)
    out_dir = Path(out_dir)
    label_map = load_label_map(Path(labels_xlsx) if labels_xlsx else None)

    train_ratio = 1.0 - test_ratio - val_ratio
    if train_ratio <= 0:
        raise ValueError("test_ratio + val_ratio must leave room for train")

    splits = build_split_samples(
        images_dir,
        masks_dir,
        label_map,
        test_ratio=test_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )
    desc = (
        f"Lung nodule COCO (stratified "
        f"train={train_ratio:.2f}/val={val_ratio:.2f}/test={test_ratio:.2f}, "
        f"seed={seed})"
    )
    for split_name, split_samples in splits.items():
        emit_coco_for_split(
            split_samples,
            out_dir / f"instances_{split_name}.json",
            min_area=min_area,
            description=desc,
        )

    manifest = {
        "seed": seed,
        "test_ratio": test_ratio,
        "val_ratio": val_ratio,
        "train_ratio": train_ratio,
        "splits": {
            name: [img.name for img, _ in rows] for name, rows in splits.items()
        },
    }
    man_path = out_dir / "split_manifest_stratified.json"
    man_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Wrote stem manifest: {man_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=str, required=True, help="images dir")
    parser.add_argument("--masks", type=str, required=True, help="masks dir")
    parser.add_argument("--out", type=str, required=True, help="output dir for coco jsons")
    parser.add_argument(
        "--labels",
        type=str,
        default=None,
        help="lung_class.xlsx with columns num/class (enables stratified split)",
    )
    parser.add_argument("--min-area", type=int, default=1, help="min area for valid bbox")
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.2,
        help="per-class test fraction (default 0.20)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.16,
        help="per-class val fraction (default 0.16; train gets the rest)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    test_ratio = args.test_ratio
    val_ratio = args.val_ratio
    if args.train_ratio is not None:
        test_ratio = max(0.0, 1.0 - args.train_ratio - args.val_ratio)
        val_ratio = args.val_ratio
        print(
            f"[compat] derived test_ratio={test_ratio:.3f} "
            f"from train_ratio={args.train_ratio} val_ratio={args.val_ratio}"
        )

    main(
        args.images,
        args.masks,
        args.out,
        labels_xlsx=args.labels,
        min_area=args.min_area,
        test_ratio=test_ratio,
        val_ratio=val_ratio,
        seed=args.seed,
    )
