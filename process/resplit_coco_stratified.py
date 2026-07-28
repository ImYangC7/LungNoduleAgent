"""Re-split existing COCO JSONs with label-stratified 64/16/20 partitions.

Merges ``instances_{train,val,test}.json``, reassigns images (and their
annotations) into new splits using AIS/MIA/IAC stratification, and writes
them back. Does **not** re-read masks — bbox annotations are preserved.

Also optionally refreshes caption JSONL splits.

Usage::

    python process/resplit_coco_stratified.py \\
        --coco-dir shenzhen_coco \\
        --labels shenzhen_processed/lung_class.xlsx \\
        --test-ratio 0.2 --val-ratio 0.16 --seed 42 \\
        --manifest shenzhen_processed/lung_train.jsonl \\
        --also-copy-annotations data/shenzhen_processed/dataset/annotations
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

_PROCESS_DIR = Path(__file__).resolve().parent
_ROOT = _PROCESS_DIR.parent
if str(_PROCESS_DIR) not in sys.path:
    sys.path.insert(0, str(_PROCESS_DIR))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from stratified_split import (  # noqa: E402
    label_histogram,
    load_label_map,
    report_split_balance,
    stratified_split,
)


def load_merged_coco(coco_dir: Path) -> tuple[dict, dict[str, dict], dict[str, list]]:
    """Return (template_meta, lower(file_name)→image, lower(file_name)→[anns])."""
    images_by_name: dict[str, dict] = {}
    anns_by_name: dict[str, list] = defaultdict(list)
    template = None
    for split in ("train", "val", "test"):
        path = coco_dir / f"instances_{split}.json"
        if not path.exists():
            raise FileNotFoundError(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if template is None:
            template = {
                "info": data.get("info", {}),
                "licenses": data.get("licenses", []),
                "categories": data.get("categories", []),
            }
        local_id_to_key = {}
        for im in data["images"]:
            key = Path(im["file_name"]).name.lower()
            local_id_to_key[im["id"]] = key
            images_by_name.setdefault(key, dict(im))
        for ann in data["annotations"]:
            key = local_id_to_key.get(ann["image_id"])
            if key is not None:
                anns_by_name[key].append(dict(ann))
    assert template is not None
    return template, images_by_name, anns_by_name


def write_split_coco(
    out_path: Path,
    template: dict,
    image_keys: list[str],
    images_by_name: dict[str, dict],
    anns_by_name: dict[str, list],
    description: str,
) -> None:
    images = []
    annotations = []
    img_id = 1
    ann_id = 1
    for key in image_keys:
        im = dict(images_by_name[key])
        im["id"] = img_id
        images.append(im)
        for ann in anns_by_name.get(key, []):
            new_ann = dict(ann)
            new_ann["id"] = ann_id
            new_ann["image_id"] = img_id
            annotations.append(new_ann)
            ann_id += 1
        img_id += 1

    coco = {
        "info": {**template.get("info", {}), "description": description},
        "licenses": template.get("licenses", []),
        "categories": template.get("categories", []),
        "images": images,
        "annotations": annotations,
    }
    out_path.write_text(json.dumps(coco, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_path}  images={len(images)}  anns={len(annotations)}")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def filter_manifest(manifest: Path, keys: set[str]) -> list[dict]:
    rows = []
    with manifest.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if Path(rec["image"]).name.lower() in keys:
                rows.append(rec)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--coco-dir", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--val-ratio", type=float, default=0.16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--backup-dir",
        type=Path,
        default=None,
        help="Copy original instances_*.json here before overwriting "
             "(default: <coco-dir>/backup_before_stratified).",
    )
    ap.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Full caption JSONL; if set, rewrite lung_{train,eval}_split.jsonl "
             "next to it (train∪val / test).",
    )
    ap.add_argument(
        "--also-copy-annotations",
        type=Path,
        action="append",
        default=[],
        help="Extra dirs to mirror the new instances_*.json into (repeatable).",
    )
    args = ap.parse_args()

    coco_dir = args.coco_dir
    label_map = load_label_map(args.labels)
    template, images_by_name, anns_by_name = load_merged_coco(coco_dir)

    keys = sorted(images_by_name.keys())
    labels = [label_map.get(Path(k).stem.lower(), "UNKNOWN") for k in keys]
    print(f"[merged] {len(keys)} images from {coco_dir}")
    print(f"[labels] {label_histogram(labels)}")

    splits = stratified_split(
        keys,
        labels,
        test_ratio=args.test_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    split_labs = {
        name: [label_map.get(Path(k).stem.lower(), "UNKNOWN") for k in rows]
        for name, rows in splits.items()
    }
    print("[balance]")
    print(report_split_balance(split_labs))
    total = sum(len(v) for v in splits.values())
    print(
        f"[ratios] train={len(splits['train'])/total:.3f} "
        f"val={len(splits['val'])/total:.3f} "
        f"test={len(splits['test'])/total:.3f} "
        f"(targets {1-args.test_ratio-args.val_ratio:.2f}/"
        f"{args.val_ratio:.2f}/{args.test_ratio:.2f})"
    )

    backup_dir = args.backup_dir or (coco_dir / "backup_before_stratified")
    backup_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        src = coco_dir / f"instances_{split}.json"
        dst = backup_dir / f"instances_{split}.json"
        shutil.copy2(src, dst)
    print(f"[backup] originals → {backup_dir}")

    train_ratio = 1.0 - args.test_ratio - args.val_ratio
    desc = (
        f"Lung nodule COCO (stratified "
        f"train={train_ratio:.2f}/val={args.val_ratio:.2f}/test={args.test_ratio:.2f}, "
        f"seed={args.seed})"
    )
    for split_name, split_keys in splits.items():
        write_split_coco(
            coco_dir / f"instances_{split_name}.json",
            template,
            split_keys,
            images_by_name,
            anns_by_name,
            desc,
        )

    man_path = coco_dir / "split_manifest_stratified.json"
    man_path.write_text(
        json.dumps(
            {
                "seed": args.seed,
                "test_ratio": args.test_ratio,
                "val_ratio": args.val_ratio,
                "train_ratio": train_ratio,
                "splits": {
                    k: [images_by_name[name]["file_name"] for name in rows]
                    for k, rows in splits.items()
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {man_path}")

    for copy_dir in args.also_copy_annotations:
        copy_dir.mkdir(parents=True, exist_ok=True)
        for split in ("train", "val", "test"):
            src = coco_dir / f"instances_{split}.json"
            dst = copy_dir / f"instances_{split}.json"
            shutil.copy2(src, dst)
            print(f"[copy] {dst}")

    trainval_keys = set(splits["train"]) | set(splits["val"])
    test_keys = set(splits["test"])

    if args.manifest is not None:
        train_rows = filter_manifest(args.manifest, trainval_keys)
        eval_rows = filter_manifest(args.manifest, test_keys)
        train_out = args.manifest.parent / "lung_train_split.jsonl"
        eval_out = args.manifest.parent / "lung_eval_split.jsonl"
        write_jsonl(train_out, train_rows)
        write_jsonl(eval_out, eval_rows)
        print(f"[jsonl] train∪val={len(train_rows)} → {train_out}")
        print(f"[jsonl] test     ={len(eval_rows)} → {eval_out}")

        # Mirror Shenzhen splits into simulated_radiologist/training (canonical
        # path used by stage-2 docs). Beida keeps splits under beida_processed/.
        if "shenzhen" in str(args.manifest).lower():
            train_mirror = _ROOT / "simulated_radiologist/training/lung_train_split.jsonl"
            eval_mirror = _ROOT / "simulated_radiologist/training/lung_eval_split.jsonl"
            write_jsonl(train_mirror, train_rows)
            write_jsonl(eval_mirror, eval_rows)
            print(f"[jsonl] mirrored → {train_mirror.parent}")


if __name__ == "__main__":
    main()
