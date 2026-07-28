"""Finalize ALL stratified split artifacts after COCO resplit.

Does:
  1. (optional) re-run ``resplit_coco_stratified`` for Shenzhen + Beida
  2. Refresh caption train/eval JSONL splits from COCO keys
  3. Filter paraphrased JSONLs so they contain ONLY train∪val stems
     (removes test leakage from the old random split)
  4. Rebuild YOLO / MMDet-style image+label folders from the new COCO JSON
  5. Print a final balance + leak check

Usage (from repo root)::

    python process/finalize_all_splits.py
    python process/finalize_all_splits.py --skip-resplit   # if COCO already done
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_PROCESS = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROCESS))
sys.path.insert(0, str(_ROOT))

from stratified_split import load_label_map, report_split_balance  # noqa: E402


def _stems_from_jsonl(path: Path) -> set[str]:
    out: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            out.add(Path(json.loads(line)["image"]).name.lower())
    return out


def _coco_keys(coco_dir: Path, splits: tuple[str, ...]) -> set[str]:
    keys: set[str] = set()
    for split in splits:
        data = json.loads((coco_dir / f"instances_{split}.json").read_text(encoding="utf-8"))
        for im in data["images"]:
            keys.add(Path(im["file_name"]).name.lower())
    return keys


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def filter_jsonl_by_keys(src: Path, keys: set[str], dst: Path) -> int:
    rows = [
        r for r in load_jsonl(src)
        if Path(r["image"]).name.lower() in keys
    ]
    write_jsonl(dst, rows)
    print(f"[filter] {src.name} → {dst}  kept={len(rows)}")
    return len(rows)


def filter_paraphrased(src: Path, allow_keys: set[str], dst: Path) -> None:
    if not src.exists():
        print(f"[skip] paraphrased missing: {src}")
        return
    backup = src.with_suffix(src.suffix + ".before_stratified.bak")
    if not backup.exists():
        shutil.copy2(src, backup)
        print(f"[backup] {backup}")
    n = filter_jsonl_by_keys(src, allow_keys, dst)
    # Also report unique stems
    stems = {Path(r["image"]).name.lower() for r in load_jsonl(dst)}
    leak = stems - allow_keys
    print(f"         unique_stems={len(stems)}  leak_vs_allow={len(leak)}")


def coco2yolo_bbox(bbox, img_w, img_h):
    x, y, w, h = bbox
    return [(x + w / 2) / img_w, (y + h / 2) / img_h, w / img_w, h / img_h]


def rebuild_split_folders(
    coco_dir: Path,
    img_dir: Path,
    mask_dir: Path | None,
    out_dir: Path,
    layout: str = "images_split",
) -> None:
    """Rebuild detection folders from COCO.

    layout:
      * ``images_split`` → ``out/images/{split}/``, ``out/labels/{split}/``,
        optional ``out/masks/{split}/``  (MMDet/ultralytics hybrid used under data/)
      * ``split_images`` → ``out/{split}/images/``, ``out/{split}/labels/``
        (beida_yolo style)
    """
    for split in ("train", "val", "test"):
        ann_file = coco_dir / f"instances_{split}.json"
        data = json.loads(ann_file.read_text(encoding="utf-8"))
        images = {im["id"]: im for im in data["images"]}
        cat2idx = {c["id"]: i for i, c in enumerate(data["categories"])}
        anns_by: dict[int, list] = defaultdict(list)
        for ann in data["annotations"]:
            anns_by[ann["image_id"]].append(ann)

        if layout == "images_split":
            yolo_img = out_dir / "images" / split
            yolo_lab = out_dir / "labels" / split
            yolo_msk = out_dir / "masks" / split if mask_dir else None
        else:
            yolo_img = out_dir / split / "images"
            yolo_lab = out_dir / split / "labels"
            yolo_msk = out_dir / split / "masks" if mask_dir else None

        # Clean old split dirs so stale files from the previous random split
        # cannot linger.
        for d in (yolo_img, yolo_lab, yolo_msk):
            if d is not None and d.exists():
                shutil.rmtree(d)
            if d is not None:
                d.mkdir(parents=True, exist_ok=True)

        n_linked = 0
        for img_id, im in images.items():
            name = im["file_name"]
            w, h = im["width"], im["height"]
            lines = []
            for ann in anns_by.get(img_id, []):
                if ann.get("iscrowd", 0):
                    continue
                bb = coco2yolo_bbox(ann["bbox"], w, h)
                lines.append(
                    f"{cat2idx[ann['category_id']]} "
                    + " ".join(f"{v:.6f}" for v in bb)
                )
            stem = Path(name).stem
            (yolo_lab / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

            src = img_dir / name
            if not src.exists():
                src = img_dir / name.lower()
            dst = yolo_img / src.name
            _link_or_copy(src, dst)
            n_linked += 1

            if yolo_msk is not None and mask_dir is not None:
                msrc = mask_dir / name
                if not msrc.exists():
                    msrc = mask_dir / name.lower()
                if msrc.exists():
                    _link_or_copy(msrc, yolo_msk / msrc.name)

        print(f"[yolo/{layout}] {out_dir} {split}: {n_linked} images")


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def run_resplit(dataset: str) -> None:
    from resplit_coco_stratified import main as resplit_main

    if dataset == "shenzhen":
        argv = [
            "resplit_coco_stratified.py",
            "--coco-dir", str(_ROOT / "shenzhen_coco"),
            "--labels", str(_ROOT / "shenzhen_processed/lung_class.xlsx"),
            "--test-ratio", "0.2",
            "--val-ratio", "0.16",
            "--seed", "42",
            "--manifest", str(_ROOT / "shenzhen_processed/lung_train.jsonl"),
            "--also-copy-annotations",
            str(_ROOT / "data/shenzhen_processed/dataset/annotations"),
        ]
    else:
        argv = [
            "resplit_coco_stratified.py",
            "--coco-dir", str(_ROOT / "beida_coco"),
            "--labels", str(_ROOT / "beida_processed/lung_class.xlsx"),
            "--test-ratio", "0.2",
            "--val-ratio", "0.16",
            "--seed", "42",
            "--manifest", str(_ROOT / "beida_processed/lung_train.jsonl"),
            "--also-copy-annotations",
            str(_ROOT / "data/beida_processed/dataset/annotations"),
        ]
    old = sys.argv
    sys.argv = argv
    try:
        resplit_main()
    finally:
        sys.argv = old


def verify(dataset: str) -> None:
    if dataset == "shenzhen":
        coco = _ROOT / "shenzhen_coco"
        labels = load_label_map(_ROOT / "shenzhen_processed/lung_class.xlsx")
        eval_jsonl = _ROOT / "shenzhen_processed/lung_eval_split.jsonl"
        train_jsonl = _ROOT / "shenzhen_processed/lung_train_split.jsonl"
        para = _ROOT / "shenzhen_processed/lung_train_paraphrased.jsonl"
    else:
        coco = _ROOT / "beida_coco"
        labels = load_label_map(_ROOT / "beida_processed/lung_class.xlsx")
        eval_jsonl = _ROOT / "beida_processed/lung_eval_split.jsonl"
        train_jsonl = _ROOT / "beida_processed/lung_train_split.jsonl"
        para = _ROOT / "beida_processed/lung_train_paraphrased.jsonl"

    split_labs = {}
    for split in ("train", "val", "test"):
        data = json.loads((coco / f"instances_{split}.json").read_text(encoding="utf-8"))
        labs = [
            labels.get(Path(im["file_name"]).stem.lower(), "UNKNOWN")
            for im in data["images"]
        ]
        split_labs[split] = labs
    print(f"\n=== {dataset} balance ===")
    print(report_split_balance(split_labs))

    te = _coco_keys(coco, ("test",))
    tv = _coco_keys(coco, ("train", "val"))
    ev = _stems_from_jsonl(eval_jsonl) if eval_jsonl.exists() else set()
    tr = _stems_from_jsonl(train_jsonl) if train_jsonl.exists() else set()
    print(f"jsonl train∩eval={len(tr & ev)}  eval⊆test={ev <= te}  train⊆train∪val={tr <= tv}")
    if para.exists():
        pr = _stems_from_jsonl(para)
        print(f"paraphrased∩test={len(pr & te)}  paraphrased⊆train∪val={pr <= tv}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-resplit", action="store_true",
                    help="Skip COCO rewrite (use existing stratified JSONs).")
    ap.add_argument("--datasets", nargs="+", default=["shenzhen", "beida"],
                    choices=["shenzhen", "beida"])
    args = ap.parse_args()

    for ds in args.datasets:
        print("\n" + "#" * 72)
        print(f"# DATASET: {ds}")
        print("#" * 72)
        if not args.skip_resplit:
            run_resplit(ds)

        if ds == "shenzhen":
            coco = _ROOT / "shenzhen_coco"
            img_dir = _ROOT / "shenzhen_processed/images"
            mask_dir = _ROOT / "shenzhen_processed/masks"
            full_jsonl = _ROOT / "shenzhen_processed/lung_train.jsonl"
            train_split = _ROOT / "shenzhen_processed/lung_train_split.jsonl"
            eval_split = _ROOT / "shenzhen_processed/lung_eval_split.jsonl"
            para = _ROOT / "shenzhen_processed/lung_train_paraphrased.jsonl"
            yolo_data = _ROOT / "data/shenzhen_processed/dataset"
            yolo_alt = _ROOT / "shenzhen_yolo"
        else:
            coco = _ROOT / "beida_coco"
            img_dir = _ROOT / "beida_processed/images"
            mask_dir = _ROOT / "beida_processed/masks"
            full_jsonl = _ROOT / "beida_processed/lung_train.jsonl"
            train_split = _ROOT / "beida_processed/lung_train_split.jsonl"
            eval_split = _ROOT / "beida_processed/lung_eval_split.jsonl"
            para = _ROOT / "beida_processed/lung_train_paraphrased.jsonl"
            yolo_data = _ROOT / "data/beida_processed/dataset"
            yolo_alt = _ROOT / "beida_yolo"

        trainval = _coco_keys(coco, ("train", "val"))
        test = _coco_keys(coco, ("test",))

        # Caption splits (resplit already wrote these; re-assert from COCO keys)
        if full_jsonl.exists():
            filter_jsonl_by_keys(full_jsonl, trainval, train_split)
            filter_jsonl_by_keys(full_jsonl, test, eval_split)
            if ds == "shenzhen":
                filter_jsonl_by_keys(
                    full_jsonl, trainval,
                    _ROOT / "simulated_radiologist/training/lung_train_split.jsonl",
                )
                filter_jsonl_by_keys(
                    full_jsonl, test,
                    _ROOT / "simulated_radiologist/training/lung_eval_split.jsonl",
                )

        # paraphrased: keep only train∪val
        filter_paraphrased(para, trainval, para)

        # detection folders
        rebuild_split_folders(
            coco, img_dir, mask_dir, yolo_data, layout="images_split"
        )
        rebuild_split_folders(
            coco, img_dir, None, yolo_alt, layout="split_images"
        )

        verify(ds)
    print("\n[done] all stratified split artifacts refreshed.")


if __name__ == "__main__":
    main()
