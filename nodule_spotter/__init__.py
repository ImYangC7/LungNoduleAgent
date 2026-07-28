"""Nodule Spotter — multi-expert nodule detection pipeline.

Implements the first module of the LungNoduleAgent paper:

    CT slices  ──►  Mixture of Experts (N detection models, parallel)
                 ──►  Mask Clustering (DBSCAN over 1 - IoU)
                 ──►  Judging Panel (VLM consensus, sign × confidence)
                 ──►  Final masks M

The public entry point is :class:`NoduleSpotter` in :mod:`.pipeline`.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Keep EasyAgent importable when the parent project has not been installed.
_EASYAGENT = Path(__file__).resolve().parent.parent / "EasyAgent"
if _EASYAGENT.exists() and str(_EASYAGENT) not in sys.path:
    sys.path.insert(0, str(_EASYAGENT))

from nodule_spotter.clustering import MaskClusterer  # noqa: E402
from nodule_spotter.inference import MMDetInferencer  # noqa: E402
from nodule_spotter.moe import MixtureOfExperts  # noqa: E402
from nodule_spotter.types import (  # noqa: E402
    ClusterResult,
    JudgeVote,
    JudgedMask,
    Mask,
    MaskCandidate,
    SpotterOutput,
)


def __getattr__(name: str):
    if name in {"JudgingPanel", "VLMJudge"}:
        from nodule_spotter.judging_panel import JudgingPanel, VLMJudge
        return {"JudgingPanel": JudgingPanel, "VLMJudge": VLMJudge}[name]
    if name == "NoduleSpotter":
        from nodule_spotter.pipeline import NoduleSpotter
        return NoduleSpotter
    raise AttributeError(name)


__all__ = [
    "ClusterResult",
    "JudgeVote",
    "JudgedMask",
    "JudgingPanel",
    "Mask",
    "MaskCandidate",
    "MaskClusterer",
    "MMDetInferencer",
    "MixtureOfExperts",
    "NoduleSpotter",
    "SpotterOutput",
    "VLMJudge",
]
