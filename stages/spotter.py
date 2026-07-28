"""Stage 1 — Nodule detection (nodule_spotter).

Disabled by default. Enable when processing raw CT slices without
pre-existing segmentation masks.
"""
from __future__ import annotations

from ..case import PipelineCase
from ..config import SpotterConfig
from .base import BaseStage


class SpotterStage(BaseStage):
    def __init__(self, cfg: SpotterConfig, verbose: bool = False):
        super().__init__(cfg, verbose=verbose)

    def _guard(self, case: PipelineCase) -> bool:
        # Skip detection if a mask was already provided externally.
        if case.mask_path is not None and case.mask_path.exists():
            self._log.debug("%s: mask already present, skipping spotter", case.case_id)
            return False
        return case.image_path.exists()

    async def _execute(self, case: PipelineCase) -> None:
        import numpy as np
        from PIL import Image
        from nodule_spotter.pipeline import NoduleSpotter
        from nodule_spotter.moe import MixtureOfExperts
        from nodule_spotter.clustering import MaskClusterer
        from nodule_spotter.detectors import build_detector

        detectors = [build_detector(spec) for spec in self._cfg.detectors]
        if not detectors:
            raise RuntimeError("No detectors configured in spotter.detectors.")

        moe = MixtureOfExperts(
            detectors,
            max_concurrency=self._cfg.max_concurrency,
            fail_fast=self._cfg.fail_fast,
        )
        clusterer = MaskClusterer(
            eps=self._cfg.cluster_eps,
            min_samples=self._cfg.cluster_min_samples,
            min_unique_experts=self._cfg.cluster_min_unique_experts,
        )

        panel = None
        if self._cfg.panel:
            from agentbase.model.litellm_model import LiteLLMModel
            from nodule_spotter.judging_panel import JudgingPanel, VLMJudge
            p = self._cfg.panel
            model_id = p["model"]
            if "/" not in model_id:
                model_id = f"openai/{model_id}"
            panel_model = LiteLLMModel(
                model_id,
                api_base=p.get("api_base"),
                api_key=p.get("api_key", "dummy"),
            )
            panel = JudgingPanel(judges=[VLMJudge(name="vlm_judge", model=panel_model)])

        spotter = NoduleSpotter(
            moe=moe,
            clusterer=clusterer,
            panel=panel,
            max_masks=self._cfg.max_masks,
        )
        img = np.array(Image.open(case.image_path).convert("L"), dtype=np.float32)
        result = await spotter.spot_slice(img)

        if not result.final_masks:
            raise RuntimeError("No nodule candidates survived the judging panel.")

        mask_path = case.image_path.parent / f"{case.case_id}_detected_mask.png"
        Image.fromarray((result.final_masks[0] * 255).astype("uint8")).save(mask_path)
        case.mask_path = mask_path
        self._log.info("%s → %s", case.case_id, mask_path.name)
