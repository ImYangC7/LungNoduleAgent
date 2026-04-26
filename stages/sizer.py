"""Stage 2 — Nodule size measurement (nodule_sizer).

Measures long/short diameter from the binary mask and stores the size
in case.size_suffix. If a report is already present (user-supplied),
the suffix is appended now; if RadiologistStage runs next, it will
append it after generating the DAM report.
"""
from __future__ import annotations

from ..case import PipelineCase
from ..config import SizerConfig
from .base import BaseStage

_SIZE_SENTENCE = "Nodule size: long diameter {long:.2f} cm, short diameter {short:.2f} cm."


class SizerStage(BaseStage):
    def __init__(self, cfg: SizerConfig, verbose: bool = False):
        super().__init__(cfg, verbose=verbose)

    def _guard(self, case: PipelineCase) -> bool:
        return case.mask_path is not None and case.mask_path.exists()

    async def _execute(self, case: PipelineCase) -> None:
        from nodule_sizer.measure import measure_nodule

        size = measure_nodule(case.mask_path, self._cfg.pixel_spacing_cm)
        if size is None:
            raise RuntimeError("Mask has no non-zero pixels.")

        case.long_diameter_cm  = round(size.best_long_cm,  2) if size.best_long_cm  else None
        case.short_diameter_cm = round(size.best_short_cm, 2) if size.best_short_cm else None

        if case.long_diameter_cm and case.short_diameter_cm:
            case.size_suffix = _SIZE_SENTENCE.format(
                long=case.long_diameter_cm, short=case.short_diameter_cm)
            # Append now only if a pre-existing report is present and RadiologistStage
            # won't overwrite it (i.e., user supplied the report externally).
            if case.report:
                case.report = case.report.rstrip() + "  " + case.size_suffix

        self._log.info("%s → %.2f×%.2f cm",
                       case.case_id, case.long_diameter_cm or 0, case.short_diameter_cm or 0)
