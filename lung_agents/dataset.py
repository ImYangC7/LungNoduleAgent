"""Dataset loader joining the CT-report JSONL with the GT class spreadsheet.

The JSONL produced by ``simulated_radiologist`` has rows shaped like::

    {"image": "P0001201-1.png", "mask": "...", "caption": "...", "prompt": "..."}

The GT spreadsheet ``shenzhen_processed/lung_class.xlsx`` has columns
``num`` (case id without extension) and ``class`` (Chinese label).

A :class:`LungCase` bundles the report (caption), the absolute image path,
and the GT label normalized to a canonical English code.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from lung_agents.labels import CN_TO_LABEL, normalize_label


@dataclass
class LungCase:
    case_id: str          # e.g. "P0001201-1"
    report: str           # the radiology report (caption)
    image_path: Path      # absolute path to the cropped lung image
    mask_path: Path | None
    gt_label: str | None  # canonical short code (AIS / MIA / IAC) or None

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
    ):
        self._jsonl_path = Path(jsonl_path)
        self._image_root = Path(image_root)
        self._mask_root = Path(mask_root) if mask_root else None
        self._gt_xlsx_path = Path(gt_xlsx_path)
        self._gt: dict[str, str] = {}
        self._load_gt()

    # ── GT loading ──────────────────────────────────────────────────────

    def _load_gt(self) -> None:
        """Load the Excel sheet lazily; we only need pandas at load time."""
        import pandas as pd  # local import to keep import-time cheap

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
                # Skip rows with unrecognized labels rather than crashing
                continue
            self._gt[case_id] = label

    # ── Public API ──────────────────────────────────────────────────────

    def __iter__(self) -> Iterator[LungCase]:
        return self.iter_cases()

    def iter_cases(
        self,
        limit: int | None = None,
        require_gt: bool = True,
        require_image: bool = True,
    ) -> Iterator[LungCase]:
        """Yield cases from the JSONL, optionally filtering by GT/image presence."""
        count = 0
        for raw in self._iter_raw():
            image_name = raw.get("image")
            if not image_name:
                continue
            case_id = Path(image_name).stem
            gt_label = self._gt.get(case_id)
            if require_gt and gt_label is None:
                continue
            image_path = self._image_root / image_name
            if require_image and not image_path.exists():
                continue
            mask_name = raw.get("mask")
            mask_path = (
                (self._mask_root / mask_name)
                if (self._mask_root and mask_name)
                else None
            )
            yield LungCase(
                case_id=case_id,
                report=str(raw.get("caption", "")).strip(),
                image_path=image_path,
                mask_path=mask_path,
                gt_label=gt_label,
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

    # ── Convenience ─────────────────────────────────────────────────────

    @property
    def gt_size(self) -> int:
        return len(self._gt)

    def gt_for(self, case_id: str) -> str | None:
        return self._gt.get(case_id)
