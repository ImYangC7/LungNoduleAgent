"""Core data containers for one CT case flowing through the pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class PipelineCase:
    """Mutable container enriched by each pipeline stage in sequence."""

    case_id: str
    image_path: Path
    mask_path: Optional[Path] = None
    long_diameter_cm: Optional[float] = None
    short_diameter_cm: Optional[float] = None
    size_suffix: Optional[str] = None   # "Nodule size: X cm × Y cm." set by SizerStage
    raw_report: Optional[str] = None    # plain DAM output
    report: Optional[str] = None        # DAM output + size_suffix (or user-provided + suffix)
    diagnosis: Optional[str] = None     # AIS | MIA | IAC
    rationale: Optional[str] = None
    consensus_round: Optional[int] = None
    gt_label: Optional[str] = None
    errors: dict[str, str] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class DiagnosisResult:
    """Serialisable summary of one case after the full pipeline."""

    case_id: str
    diagnosis: Optional[str]
    rationale: Optional[str]
    long_diameter_cm: Optional[float]
    short_diameter_cm: Optional[float]
    report: Optional[str]
    gt_label: Optional[str]
    consensus_round: Optional[int]
    errors: dict[str, str]
    conversation: Optional[list] = None  # full round-by-round debate log

    @property
    def is_correct(self) -> Optional[bool]:
        if self.gt_label and self.diagnosis:
            return self.gt_label == self.diagnosis
        return None

    def to_dict(self) -> dict:
        return {
            "case_id": self.case_id,
            "diagnosis": self.diagnosis,
            "rationale": self.rationale,
            "long_diameter_cm": self.long_diameter_cm,
            "short_diameter_cm": self.short_diameter_cm,
            "report": self.report,
            "gt_label": self.gt_label,
            "consensus_round": self.consensus_round,
            "correct": self.is_correct,
            "errors": self.errors,
        }
