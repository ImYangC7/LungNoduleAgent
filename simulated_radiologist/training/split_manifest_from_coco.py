"""Split lung_train.jsonl using the official COCO partitions.

Stage-2 DAM convention (this script)::

    lung_train_split.jsonl  ← coco (train ∪ val) ∩ captioned images
    lung_eval_split.jsonl   ← coco test ∩ captioned images   (canonical TEST)

Detection (stage 1) still uses separate COCO train/val/test. For DAM we fold
COCO val into the training set so more captioned cases are used for finetune;
only COCO test is held out for stage-2 eval (and shared with stage-1/3 test).

Filename matching is case-insensitive (Shenzhen COCO uses lowercase names
while some manifests keep mixed ``P/p`` casing). Records keep the manifest's
original ``image``/``mask`` strings so they still resolve on disk.

Usage::

    python training/split_manifest_from_coco.py \\
        --manifest ../shenzhen_processed/lung_train.jsonl \\
        --coco-dir ../shenzhen_coco

    python training/split_manifest_from_coco.py \\
        --manifest ../beida_processed/lung_train.jsonl \\
        --coco-dir ../beida_coco
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_coco_filenames(ann_path: Path) -> list[str]:
    data = json.loads(ann_path.read_text(encoding="utf-8"))
    return [im["file_name"] for im in data["images"]]


def load_manifest(path: Path) -> dict[str, dict]:
    """Map lower(image_name) → record (first wins)."""
    by_lower: dict[str, dict] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            key = Path(rec["image"]).name.lower()
            by_lower.setdefault(key, rec)
    return by_lower


def select(records_by_lower: dict[str, dict], coco_names: list[str]):
    kept, missing = [], []
    for name in coco_names:
        rec = records_by_lower.get(Path(name).name.lower())
        if rec is None:
            missing.append(name)
        else:
            kept.append(rec)
    return kept, missing


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _report(label: str, coco_n: int, kept: list, missing: list, out_path: Path) -> None:
    print(
        f"[{label:12s}] coco={coco_n:4d}  "
        f"kept={len(kept):4d}  missing_caption={len(missing):3d}  → {out_path}"
    )
    if missing and len(missing) <= 12:
        print(f"              missing: {missing}")
    elif missing:
        print(f"              missing e.g.: {missing[:8]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, type=Path,
                    help="Full captioned JSONL (e.g. lung_train.jsonl).")
    ap.add_argument("--coco-dir", required=True, type=Path,
                    help="Directory with instances_{train,val,test}.json.")
    ap.add_argument("--train-out", type=Path, default=None,
                    help="Merged train∪val output (default: lung_train_split.jsonl).")
    ap.add_argument("--eval-out", type=Path, default=None,
                    help="Canonical TEST split (coco instances_test.json).")
    ap.add_argument("--keep-val-file", action="store_true",
                    help="Also write lung_val_split.jsonl (COCO val only). "
                         "Default: do not; stage-2 folds val into train.")
    ap.add_argument("--also-copy-to", type=Path, default=None,
                    help="Optional second directory to mirror outputs.")
    # Accepted but ignored (legacy callers).
    ap.add_argument("--val-out", type=Path, default=None)
    args = ap.parse_args()

    out_dir = args.manifest.parent
    train_out = args.train_out or (out_dir / "lung_train_split.jsonl")
    eval_out = args.eval_out or (out_dir / "lung_eval_split.jsonl")
    val_out = args.val_out or (out_dir / "lung_val_split.jsonl")

    records = load_manifest(args.manifest)
    print(f"[manifest] {len(records)} unique images from {args.manifest}")

    train_names = load_coco_filenames(args.coco_dir / "instances_train.json")
    val_names = load_coco_filenames(args.coco_dir / "instances_val.json")
    test_names = load_coco_filenames(args.coco_dir / "instances_test.json")

    train_kept, train_miss = select(records, train_names)
    val_kept, val_miss = select(records, val_names)
    test_kept, test_miss = select(records, test_names)

    # Stage-2: fold COCO val into training.
    trainval = train_kept + val_kept
    write_jsonl(train_out, trainval)
    _report(
        "train∪val",
        len(train_names) + len(val_names),
        trainval,
        train_miss + val_miss,
        train_out,
    )
    print(
        f"              (coco train kept={len(train_kept)}, "
        f"coco val kept={len(val_kept)})"
    )

    write_jsonl(eval_out, test_kept)
    _report("eval/TEST", len(test_names), test_kept, test_miss, eval_out)

    if args.keep_val_file:
        write_jsonl(val_out, val_kept)
        _report("val(only)", len(val_names), val_kept, val_miss, val_out)
    else:
        # Remove stale separate val file so stage-2 does not pick it up by mistake.
        if val_out.exists():
            val_out.unlink()
            print(f"[remove] {val_out}  (val folded into train_split)")

    train_set = {Path(r["image"]).name.lower() for r in trainval}
    test_set = {Path(r["image"]).name.lower() for r in test_kept}
    print(
        f"[check] train∪val={len(train_set)}  test={len(test_set)}  "
        f"(train∪val)∩test={len(train_set & test_set)}"
    )

    if args.also_copy_to:
        args.also_copy_to.mkdir(parents=True, exist_ok=True)
        for src, name in [
            (train_out, "lung_train_split.jsonl"),
            (eval_out, "lung_eval_split.jsonl"),
        ]:
            dst = args.also_copy_to / name
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
            print(f"[copy] {dst}")
        stale = args.also_copy_to / "lung_val_split.jsonl"
        if stale.exists() and not args.keep_val_file:
            stale.unlink()
            print(f"[remove] {stale}")


if __name__ == "__main__":
    main()
