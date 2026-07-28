"""Dataset loader joining the CT-report JSONL with the GT class spreadsheet.

JSONL rows (from DAM / with_size builds) look like::

    {"image": "...", "mask": "...", "caption": "...",
     "long_diameter_cm": 0.8, "short_diameter_cm": 0.6, ...}

or ``production_infer`` outputs that keep the GT ``caption`` and add ``pred``.

Report text priority for Stage-III: ``pred`` → ``caption`` → ``report``.
End-to-end runs therefore use the DAM-generated report when present; GT-only
JSONL (no ``pred``) still falls back to ``caption``.

When ``include_size=True`` (default), diameters from JSONL fields and/or
size sentences are kept in the report and scaffold for Stage-III.
Prefer ``lung_eval_split_with_size.jsonl`` or DAM outputs that already
carry ``long_diameter_cm`` / ``short_diameter_cm``.

``lung_class.xlsx`` is evaluation GT only (not model input).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from lung_agents.labels import CN_TO_LABEL, normalize_label
from lung_agents.scaffold import (
    StructuredNoduleScaffold,
    build_scaffold,
    resolve_case_path,
    strip_size_from_report,
)


def _as_float(v) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


@dataclass
class LungCase:
    case_id: str
    report: str
    image_path: Path
    mask_path: Path | None
    gt_label: str | None
    scaffold: StructuredNoduleScaffold | None = None

    def has_image(self) -> bool:
        return self.image_path.exists()


class LungDataset:
    """Loads the JSONL + GT spreadsheet and yields :class:`LungCase`."""

    def __init__(
        self,
        jsonl_path: str | Path,
        image_root: str | Path,
        gt_xlsx_path: str | Path,
        mask_root: str | Path | None = None,
        use_scaffold: bool = True,
        estimate_solid_from_mask: bool = False,
        include_size: bool = True,
        use_stage1_classifier_prior: bool = False,
    ):
        self._jsonl_path = Path(jsonl_path)
        self._image_root = Path(image_root)
        self._mask_root = Path(mask_root) if mask_root else None
        self._gt_xlsx_path = Path(gt_xlsx_path)
        self._use_scaffold = use_scaffold
        self._estimate_solid_from_mask = estimate_solid_from_mask
        self._include_size = include_size
        self._use_stage1_classifier_prior = use_stage1_classifier_prior
        self._gt: dict[str, str] = {}
        self._gt_lower: dict[str, str] = {}
        self._load_gt()

    def _load_gt(self) -> None:
        import pandas as pd

        df = pd.read_excel(self._gt_xlsx_path)
        if "num" not in df.columns or "class" not in df.columns:
            raise ValueError(
                f"GT xlsx must have columns 'num' and 'class'; got {df.columns.tolist()}"
            )
        for _, row in df.iterrows():
            case_id = str(row["num"]).strip()
            cn_label = str(row["class"]).strip()
            label = CN_TO_LABEL.get(cn_label) or normalize_label(cn_label)
            if label is None:
                continue
            self._gt[case_id] = label
            self._gt_lower.setdefault(case_id.lower(), label)

    def _lookup_gt(self, case_id: str) -> str | None:
        return self._gt.get(case_id) or self._gt_lower.get(case_id.lower())

    def __iter__(self) -> Iterator[LungCase]:
        return self.iter_cases()

    def iter_cases(
        self,
        limit: int | None = None,
        require_gt: bool = True,
        require_image: bool = True,
    ) -> Iterator[LungCase]:
        count = 0
        for raw in self._iter_raw():
            image_name = raw.get("image")
            if not image_name:
                continue
            case_id = Path(image_name).stem
            gt_label = self._lookup_gt(case_id)
            if require_gt and gt_label is None:
                continue
            image_path = resolve_case_path(self._image_root, image_name)
            if image_path is None:
                image_path = self._image_root / image_name
            if require_image and not image_path.exists():
                continue
            mask_name = raw.get("mask")
            mask_path = (
                resolve_case_path(self._mask_root, mask_name)
                if (self._mask_root and mask_name)
                else None
            )

            raw_text = str(
                raw.get("pred") or raw.get("caption") or raw.get("report") or ""
            ).strip()
            if self._include_size:
                report = raw_text
            else:
                report = strip_size_from_report(raw_text)

            ld = _as_float(raw.get("long_diameter_cm"))
            sd = _as_float(raw.get("short_diameter_cm"))

            scaffold = None
            if self._use_scaffold:
                scaffold = build_scaffold(
                    case_id=case_id,
                    report=report,
                    image_path=image_path if image_path.exists() else None,
                    mask_path=mask_path,
                    long_diameter_cm=ld if self._include_size else None,
                    short_diameter_cm=sd if self._include_size else None,
                    estimate_solid_from_mask=self._estimate_solid_from_mask,
                    include_size=self._include_size,
                    use_stage1_classifier_prior=self._use_stage1_classifier_prior,
                )

            yield LungCase(
                case_id=case_id,
                report=report,
                image_path=image_path,
                mask_path=mask_path,
                gt_label=gt_label,
                scaffold=scaffold,
            )
            count += 1
            if limit is not None and count >= limit:
                return

    def _iter_raw(self) -> Iterable[dict]:
        with self._jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue

    @property
    def gt_size(self) -> int:
        return len(self._gt)

    def gt_for(self, case_id: str) -> str | None:
        return self._lookup_gt(case_id)
