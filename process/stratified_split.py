"""Stratified train / val / test splitting by AIS/MIA/IAC labels.

Used by ``prepare_coco.py`` (from images+masks) and
``resplit_coco_stratified.py`` (rewrite existing COCO JSONs).

Default ratios: train 64% / val 16% / test 20%. Each class is split with
the same ratios so label proportions stay matched across splits.
"""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from typing import Hashable, Iterable, Sequence, TypeVar

T = TypeVar("T")


def _counts_for_ratio(n: int, test_ratio: float, val_ratio: float) -> tuple[int, int, int]:
    """Return (n_train, n_val, n_test) summing to ``n``."""
    if n <= 0:
        return 0, 0, 0
    if not (0.0 <= test_ratio < 1.0 and 0.0 <= val_ratio < 1.0):
        raise ValueError("ratios must be in [0, 1)")
    if test_ratio + val_ratio >= 1.0:
        raise ValueError("test_ratio + val_ratio must be < 1")

    n_test = int(math.floor(n * test_ratio + 1e-9))
    n_val = int(math.floor(n * val_ratio + 1e-9))
    # Ensure tiny classes still contribute to test when n>=5 and test_ratio>0.
    if n_test == 0 and test_ratio > 0 and n >= 5:
        n_test = 1
    if n_val == 0 and val_ratio > 0 and n - n_test >= 5:
        n_val = 1
    # Prefer keeping at least one train sample when possible.
    if n_test + n_val >= n:
        overflow = n_test + n_val - (n - 1)
        take_from_val = min(overflow, n_val)
        n_val -= take_from_val
        overflow -= take_from_val
        n_test = max(0, n_test - overflow)
    n_train = n - n_val - n_test
    return n_train, n_val, n_test


def stratified_split(
    items: Sequence[T],
    labels: Sequence[Hashable],
    *,
    test_ratio: float = 0.2,
    val_ratio: float = 0.16,
    seed: int = 42,
) -> dict[str, list[T]]:
    """Split ``items`` into train/val/test with per-label ratios.

    Parameters
    ----------
    items, labels :
        Parallel sequences; ``labels[i]`` is the stratum for ``items[i]``.
    test_ratio, val_ratio :
        Fractions of *each* stratum. Train gets the remainder
        ``1 - test_ratio - val_ratio``.
    seed :
        RNG seed (deterministic).
    """
    if len(items) != len(labels):
        raise ValueError("items and labels must have the same length")

    rng = random.Random(seed)
    by_label: dict[Hashable, list[T]] = defaultdict(list)
    for item, lab in zip(items, labels):
        by_label[lab].append(item)

    splits: dict[str, list[T]] = {"train": [], "val": [], "test": []}
    for lab in sorted(by_label.keys(), key=lambda x: str(x)):
        bucket = list(by_label[lab])
        rng.shuffle(bucket)
        n_train, n_val, n_test = _counts_for_ratio(
            len(bucket), test_ratio=test_ratio, val_ratio=val_ratio
        )
        test_part = bucket[:n_test]
        val_part = bucket[n_test : n_test + n_val]
        train_part = bucket[n_test + n_val :]
        splits["test"].extend(test_part)
        splits["val"].extend(val_part)
        splits["train"].extend(train_part)

    # Final shuffle within each split so class blocks are not contiguous.
    for key in splits:
        rng.shuffle(splits[key])
    return splits


def label_histogram(labels: Iterable[Hashable]) -> dict[str, int]:
    return {str(k): v for k, v in sorted(Counter(labels).items(), key=lambda kv: str(kv[0]))}


def load_label_map(xlsx_path: "Path | None") -> dict[str, str]:
    """Map lower(stem) → AIS/MIA/IAC from ``lung_class.xlsx``."""
    from pathlib import Path
    import sys

    if xlsx_path is None:
        return {}
    xlsx_path = Path(xlsx_path)
    import pandas as pd

    try:
        root = Path(__file__).resolve().parents[1]
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from lung_agents.labels import CN_TO_LABEL, normalize_label
    except Exception:  # pragma: no cover
        CN_TO_LABEL = {
            "浸润前腺癌": "AIS",
            "微浸润腺癌": "MIA",
            "浸润性腺癌": "IAC",
        }

        def normalize_label(raw: str | None):
            if not raw:
                return None
            t = str(raw).strip().upper()
            return t if t in ("AIS", "MIA", "IAC") else None

    df = pd.read_excel(xlsx_path)
    if "num" not in df.columns or "class" not in df.columns:
        raise ValueError(
            f"labels xlsx must have columns 'num' and 'class'; got {df.columns.tolist()}"
        )
    out: dict[str, str] = {}
    for _, row in df.iterrows():
        stem = str(row["num"]).strip()
        cn = str(row["class"]).strip()
        lab = CN_TO_LABEL.get(cn) or normalize_label(cn)
        if lab is None:
            continue
        out[stem.lower()] = lab
    return out


def report_split_balance(
    split_labels: dict[str, Sequence[Hashable]],
) -> str:
    """Human-readable per-split class counts and percentages."""
    lines: list[str] = []
    all_labels = sorted(
        {str(lab) for labs in split_labels.values() for lab in labs}
    )
    header = f"{'split':8s} {'n':>5s}" + "".join(f" {lab:>14s}" for lab in all_labels)
    lines.append(header)
    for split, labs in split_labels.items():
        n = len(labs)
        counts = Counter(str(x) for x in labs)
        cells = "".join(
            f" {counts.get(lab, 0):4d} ({(counts.get(lab, 0) / n * 100) if n else 0:5.1f}%)"
            for lab in all_labels
        )
        lines.append(f"{split:8s} {n:5d}{cells}")
    return "\n".join(lines)
