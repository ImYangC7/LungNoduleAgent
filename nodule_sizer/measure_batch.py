#!/usr/bin/env python3
"""Batch nodule size measurement from a mask directory (no DAM).

Example::

    python -m nodule_sizer.measure_batch \\
        --masks-dir shenzhen_processed/masks \\
        --out-jsonl /tmp/sizes.jsonl

    python -m nodule_sizer.measure_batch \\
        --manifest shenzhen_processed/lung_eval_split.jsonl \\
        --masks-dir nodule_spotter_eval/shenzhen_test_pred \\
        --out-jsonl /tmp/pred_sizes.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from nodule_sizer.measure import (
    DEFAULT_PIXEL_SPACING_CM,
    measure_nodule,
    size_to_dict,
)


def _stems_from_masks(masks_dir: Path) -> list[str]:
    return sorted(
        p.stem
        for p in masks_dir.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--masks-dir", required=True)
    ap.add_argument("--manifest", default=None, help="Optional JSONL; uses image/mask stems.")
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument(
        "--pixel-spacing-cm",
        type=float,
        default=DEFAULT_PIXEL_SPACING_CM,
    )
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    masks_dir = Path(args.masks_dir)
    if args.manifest:
        records = [
            json.loads(line)
            for line in Path(args.manifest).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        stems = []
        for r in records:
            name = r.get("mask") or r.get("image") or ""
            stems.append(Path(str(name)).stem)
    else:
        stems = _stems_from_masks(masks_dir)
        records = [{"image": f"{s}.png", "mask": f"{s}.png"} for s in stems]

    if args.limit is not None:
        stems = stems[: args.limit]
        records = records[: args.limit]

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    with out_path.open("w", encoding="utf-8") as fout:
        for stem, r in zip(stems, records):
            mask_name = r.get("mask") or r.get("image") or f"{stem}.png"
            mask_path = masks_dir / Path(str(mask_name)).name
            if not mask_path.exists():
                mask_path = masks_dir / f"{stem}.png"
            size = (
                measure_nodule(mask_path, pixel_spacing_cm=args.pixel_spacing_cm)
                if mask_path.exists()
                else None
            )
            row = dict(r)
            row["case_id"] = stem
            row["mask_path"] = str(mask_path) if mask_path.exists() else None
            row.update(size_to_dict(size))
            if size is not None:
                n_ok += 1
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"[done] measured {n_ok}/{len(stems)} → {out_path} "
        f"(spacing={args.pixel_spacing_cm} cm/px)",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
