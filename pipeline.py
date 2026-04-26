"""LungNodulePipeline — four-stage CT-to-diagnosis orchestrator."""
from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Iterable, Optional

from .case import DiagnosisResult, PipelineCase
from .config import PipelineConfig
from .stages import (
    DoctorStage, RadiologistStage, SizerStage, SpotterStage,
)

log = logging.getLogger(__name__)


class LungNodulePipeline:
    def __init__(self, cfg: PipelineConfig):
        self._cfg = cfg
        verbose = cfg.verbose
        self._spotter     = SpotterStage(cfg.spotter,     verbose=verbose)
        self._sizer       = SizerStage(cfg.sizer,         verbose=verbose)
        self._radiologist = RadiologistStage(cfg.radiologist, verbose=verbose)
        self._doctor      = DoctorStage(cfg.doctor,       verbose=verbose)

    # ── single case ───────────────────────────────────────────────────

    def run(
        self,
        case_id: str,
        image_path: str | Path,
        *,
        mask_path: Optional[str | Path] = None,
        report: Optional[str] = None,
        gt_label: Optional[str] = None,
    ) -> DiagnosisResult:
        case = PipelineCase(
            case_id=case_id,
            image_path=Path(image_path),
            mask_path=Path(mask_path) if mask_path else None,
            report=report,
            gt_label=gt_label,
        )
        asyncio.run(self._run_stages(case))
        return self._to_result(case)

    # ── batch ─────────────────────────────────────────────────────────

    async def run_batch_async(
        self,
        cases: Iterable[dict],
        concurrency: Optional[int] = None,
    ) -> list[DiagnosisResult]:
        n = concurrency or self._cfg.concurrency
        sem = asyncio.Semaphore(max(1, n))

        async def _one(kwargs: dict) -> DiagnosisResult:
            async with sem:
                # run_in_executor spawns a thread with no running event loop,
                # so self.run() → asyncio.run() inside the thread is safe.
                return await asyncio.get_running_loop().run_in_executor(
                    None, lambda: self.run(**kwargs)
                )

        tasks = [asyncio.create_task(_one(c)) for c in cases]
        results = []
        for coro in asyncio.as_completed(tasks):
            results.append(await coro)
        return results

    # ── internal ──────────────────────────────────────────────────────

    async def _run_stages(self, case: PipelineCase) -> None:
        t0 = time.perf_counter()
        await self._spotter.run(case)
        await self._sizer.run(case)
        await self._radiologist.run(case)
        await self._doctor.run(case)
        case.meta["elapsed_s"] = round(time.perf_counter() - t0, 2)
        log.info("Pipeline done: %s → %s (%.1fs)",
                 case.case_id, case.diagnosis or "NO_CONSENSUS",
                 case.meta["elapsed_s"])

    @staticmethod
    def _to_result(case: PipelineCase) -> DiagnosisResult:
        return DiagnosisResult(
            case_id           = case.case_id,
            diagnosis         = case.diagnosis,
            rationale         = case.rationale,
            long_diameter_cm  = case.long_diameter_cm,
            short_diameter_cm = case.short_diameter_cm,
            report            = case.report,
            gt_label          = case.gt_label,
            consensus_round   = case.consensus_round,
            errors            = dict(case.errors),
            conversation      = case.meta.get("conversation"),
        )

    def save_result(self, result: DiagnosisResult, run_dir: str | Path) -> Path:
        out = Path(run_dir) / f"{result.case_id}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        if result.conversation is not None:
            conv_out = Path(run_dir) / f"{result.case_id}_conversation.json"
            conv_out.write_text(
                json.dumps(result.conversation, ensure_ascii=False, indent=2))
        return out
