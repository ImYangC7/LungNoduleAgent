#!/usr/bin/env python3
"""Offline Stage-I scaffold quality report (no LLM).

Example::

    python -m lung_agents.evaluate_scaffold \\
        --jsonl shenzhen_processed/lung_eval_split.jsonl \\
        --solid-from-mask
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from lung_agents.dataset import LungDataset
from lung_agents.scaffold_eval import eval_scaffolds


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--jsonl",
        default=str(root / "shenzhen_processed/lung_eval_split.jsonl"),
    )
    p.add_argument(
        "--images",
        default=str(root / "shenzhen_processed/images"),
    )
    p.add_argument(
        "--masks",
        default=str(root / "shenzhen_processed/masks"),
    )
    p.add_argument(
        "--gt",
        default=str(root / "shenzhen_processed/lung_class.xlsx"),
    )
    p.add_argument("--limit", type=int, default=None)
    p.add_argument(
        "--solid-from-mask",
        action="store_true",
        default=False,
        help="Estimate solid_component_mm from mask (default OFF).",
    )
    p.add_argument(
        "--no-solid-from-mask",
        dest="solid_from_mask",
        action="store_false",
    )
    p.add_argument("--out-json", default=None)
    args = p.parse_args()

    ds = LungDataset(
        jsonl_path=args.jsonl,
        image_root=args.images,
        gt_xlsx_path=args.gt,
        mask_root=args.masks,
        use_scaffold=True,
        estimate_solid_from_mask=args.solid_from_mask,
    )
    cases = list(ds.iter_cases(limit=args.limit))
    stats = eval_scaffolds((c.scaffold, c.gt_label) for c in cases)
    print(stats.format_report())

    # Show a few disagreements for debugging.
    print("\nDisagreements (up to 12):")
    n = 0
    for c in cases:
        if c.scaffold is None or c.gt_label is None:
            continue
        sug, rule = c.scaffold.suggested_rule()
        if sug is None or sug == c.gt_label:
            continue
        print(
            f"  {c.case_id}: gt={c.gt_label} scaffold={sug}/{rule} "
            f"density={c.scaffold.density} "
            f"long={c.scaffold.long_diameter_mm} "
            f"solid={c.scaffold.solid_component_mm}"
        )
        n += 1
        if n >= 12:
            break

    if args.out_json:
        Path(args.out_json).write_text(
            json.dumps(stats.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\nWrote {args.out_json}")


if __name__ == "__main__":
    main()
