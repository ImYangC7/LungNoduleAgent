#!/usr/bin/env python3
"""Merge GT nodule diameters into report JSONLs → ``*_with_size.jsonl``.

Sizes are parsed from ``shenzhen_processed/tabular_info_eng.xlsx``
(``Nodule size: long diameter: X cm, short diameter: Y cm``) and attached as:

  * ``long_diameter_cm`` / ``short_diameter_cm`` (floats)
  * ``size_suffix`` (paper-style sentence)
  * appended onto ``caption`` (and ``report`` if present)

Default series written under ``shenzhen_processed/``:

  * ``lung_reports_with_size.jsonl``          ← ``lung_train.jsonl``
  * ``lung_train_with_size.jsonl``            ← same as above (alias name)
  * ``lung_train_split_with_size.jsonl``      ← ``lung_train_split.jsonl``
  * ``lung_eval_split_with_size.jsonl``       ← ``lung_eval_split.jsonl``
  * ``lung_train_paraphrased_with_size.jsonl``← ``lung_train_paraphrased.jsonl``

Example::

    python -m process.build_reports_with_size
    python -m process.build_reports_with_size --limit 20
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_XLSX = ROOT / "shenzhen_processed" / "tabular_info_eng.xlsx"
DEFAULT_OUT_DIR = ROOT / "shenzhen_processed"

# Source → output basename
DEFAULT_SERIES: list[tuple[str, str]] = [
    ("lung_train.jsonl", "lung_reports_with_size.jsonl"),
    ("lung_train.jsonl", "lung_train_with_size.jsonl"),
    ("lung_train_split.jsonl", "lung_train_split_with_size.jsonl"),
    ("lung_eval_split.jsonl", "lung_eval_split_with_size.jsonl"),
    ("lung_train_paraphrased.jsonl", "lung_train_paraphrased_with_size.jsonl"),
]

DIAM_RE = re.compile(
    r"long\s*diameter\s*:\s*([\d.,]+)\s*cm\s*,\s*"
    r"short\s*diameter\s*:\s*([\d.,]+)\s*cm",
    re.IGNORECASE,
)


def parse_diameters(text: str) -> tuple[float | None, float | None]:
    m = DIAM_RE.search(text or "")
    if not m:
        return None, None
    try:
        ld = float(m.group(1).replace(",", "."))
        sd = float(m.group(2).replace(",", "."))
    except ValueError:
        return None, None
    if not (0 < sd <= ld <= 30):
        return None, None
    return ld, sd


def format_size_sentence(ld: float, sd: float) -> str:
    return f"Nodule size: long diameter {ld:g} cm, short diameter {sd:g} cm."


def load_xlsx_lookup(xlsx: Path) -> dict[str, str]:
    df = pd.read_excel(xlsx)
    if "num" not in df.columns or "gt" not in df.columns:
        raise SystemExit(f"xlsx missing num/gt columns: {list(df.columns)}")
    lookup: dict[str, str] = {}
    dups = 0
    for n, g in zip(df["num"].astype(str), df["gt"].astype(str)):
        key = n.strip().lower()
        if key in lookup:
            dups += 1
            continue
        lookup[key] = g
    if dups:
        print(f"  warning: {dups} duplicate xlsx ids — kept first", file=sys.stderr)
    return lookup


def append_size_to_text(text: str | None, sentence: str) -> str:
    cap = (text or "").rstrip()
    if cap and not cap.endswith((".", "!", "?")):
        cap = cap + "."
    sep = " " if cap else ""
    return f"{cap}{sep}{sentence}".strip()


def enrich_row(row: dict, lookup: dict[str, str]) -> tuple[dict, str]:
    """Return (new_row, status) where status in matched|added|no_xlsx|no_size."""
    case_id = Path(str(row.get("image") or row.get("mask") or "")).stem
    new_row = dict(row)
    xls_text = lookup.get(case_id.lower())
    if xls_text is None:
        new_row["long_diameter_cm"] = None
        new_row["short_diameter_cm"] = None
        new_row["size_suffix"] = None
        return new_row, "no_xlsx"

    ld, sd = parse_diameters(xls_text)
    if ld is None or sd is None:
        new_row["long_diameter_cm"] = None
        new_row["short_diameter_cm"] = None
        new_row["size_suffix"] = None
        return new_row, "no_size"

    sentence = format_size_sentence(ld, sd)
    new_row["long_diameter_cm"] = ld
    new_row["short_diameter_cm"] = sd
    new_row["size_suffix"] = sentence
    if "caption" in row or "caption" not in row:
        # Always set caption when present or create from report.
        base_cap = row.get("caption")
        if base_cap is None and row.get("report"):
            base_cap = row.get("report")
        if base_cap is not None:
            new_row["caption"] = append_size_to_text(str(base_cap), sentence)
    if row.get("report") is not None:
        new_row["report"] = append_size_to_text(str(row["report"]), sentence)
    return new_row, "added"


def convert_one(
    src: Path,
    dst: Path,
    lookup: dict[str, str],
    *,
    limit: int | None = None,
) -> dict[str, int]:
    rows: list[dict] = []
    with src.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break

    stats = {"rows": 0, "added": 0, "no_xlsx": 0, "no_size": 0}
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as fout:
        for row in rows:
            new_row, status = enrich_row(row, lookup)
            stats["rows"] += 1
            if status == "added":
                stats["added"] += 1
            elif status == "no_xlsx":
                stats["no_xlsx"] += 1
            else:
                stats["no_size"] += 1
            fout.write(json.dumps(new_row, ensure_ascii=False) + "\n")
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xlsx", type=Path, default=DEFAULT_XLSX)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument(
        "--src-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory containing source lung_*.jsonl files.",
    )
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional output basenames to build (default: full series).",
    )
    args = ap.parse_args()

    if not args.xlsx.exists():
        print(f"FATAL: missing {args.xlsx}", file=sys.stderr)
        return 1

    print(f"reading {args.xlsx}")
    lookup = load_xlsx_lookup(args.xlsx)
    print(f"  xlsx cases: {len(lookup)}")

    series = DEFAULT_SERIES
    if args.only:
        want = set(args.only)
        series = [(s, o) for s, o in DEFAULT_SERIES if o in want]
        if not series:
            print(f"FATAL: --only matched nothing: {args.only}", file=sys.stderr)
            return 1

    for src_name, out_name in series:
        src = args.src_dir / src_name
        dst = args.out_dir / out_name
        if not src.exists():
            print(f"  SKIP missing source {src}", file=sys.stderr)
            continue
        stats = convert_one(src, dst, lookup, limit=args.limit)
        pct = 100.0 * stats["added"] / max(1, stats["rows"])
        print(
            f"  {out_name}: {stats['added']}/{stats['rows']} sized "
            f"({pct:.1f}%)  no_xlsx={stats['no_xlsx']} "
            f"no_size={stats['no_size']}  → {dst}"
        )

    # Spot-check eval split if written.
    sample = args.out_dir / "lung_eval_split_with_size.jsonl"
    if sample.exists():
        first = json.loads(sample.read_text(encoding="utf-8").splitlines()[0])
        print("\n-- spot check (eval first row) --")
        print(
            f"  {first.get('image')}  "
            f"long={first.get('long_diameter_cm')}  "
            f"short={first.get('short_diameter_cm')}"
        )
        print(f"  caption: {(first.get('caption') or '')[-120:]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
