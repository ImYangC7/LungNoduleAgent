"""Stage-I label prior: train-fit balanced classifier over report+mask features.

Hand-written R1/R2/R4 rules alone cannot separate AIS/MIA/IAC well (histology
vs radiology gap). This module fits a class-balanced logistic regression on
``lung_train_split.jsonl`` features and exposes it as the scaffold's
suggested label + the CIExplainer surrogate ``f(scaffold)``.

Features (no millimetre sizes, no GT leakage):
  text density one-hots, mask solid-core frac/gap, soft-sign counts,
  absence counts, simple interaction flags.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from lung_agents.scaffold import (
    StructuredNoduleScaffold,
    parse_absences,
    parse_density_from_text,
    parse_soft_signs,
    probe_mask_solid_core,
)

_MARGIN = ("spiculation", "lobulation", "pleural_indentation")
_STRONG = (
    "vascular_convergence",
    "air_bronchogram",
    "fibrous_cord_extension",
    "cavity",
)
_ABS = (
    "no_air_bronchogram",
    "no_cavity",
    "smooth_sharp_interface",
    "no_adjacent_changes",
)

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent / "models" / "stage1_label_clf.joblib"
)

_CACHE: dict[str, Any] = {"model": None, "path": None}


@dataclass
class Stage1Prediction:
    label: str
    proba: dict[str, float]
    features: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "proba": dict(self.proba),
            "features": list(self.features),
        }


def feature_vector(
    *,
    text_density: str,
    soft_signs: Sequence[str],
    absences: Sequence[str],
    mask_frac: float,
    mask_gap: float,
) -> list[float]:
    soft = set(soft_signs)
    abs_set = set(absences)
    return [
        1.0 if text_density == "pure_ground_glass" else 0.0,
        1.0 if text_density == "part_solid" else 0.0,
        1.0 if text_density == "solid" else 0.0,
        float(mask_frac),
        float(mask_gap) / 100.0,
        float(len(soft & set(_MARGIN))),
        float(len(soft & set(_STRONG))),
        float(len(abs_set & set(_ABS))),
        1.0 if "smooth_sharp_interface" in abs_set else 0.0,
        1.0 if mask_frac >= 0.15 and mask_gap >= 18 else 0.0,
        float(len(soft)),
        1.0 if "spiculation" in soft else 0.0,
        1.0 if "air_bronchogram" in soft else 0.0,
    ]


def features_from_scaffold(scaffold: StructuredNoduleScaffold) -> list[float]:
    # Prefer recorded mask stats; fall back to zeros.
    frac = float(getattr(scaffold, "mask_solid_frac", None) or 0.0)
    gap = float(getattr(scaffold, "mask_solid_gap", None) or 0.0)
    # Text density before mask upgrade is stored when available.
    text_density = getattr(scaffold, "text_density", None) or scaffold.density
    return feature_vector(
        text_density=str(text_density),
        soft_signs=scaffold.soft_signs,
        absences=scaffold.absences,
        mask_frac=frac,
        mask_gap=gap,
    )


def load_model(path: str | Path | None = None):
    path = Path(path) if path else DEFAULT_MODEL_PATH
    if _CACHE["model"] is not None and _CACHE["path"] == str(path):
        return _CACHE["model"]
    if not path.exists():
        return None
    import joblib

    blob = joblib.load(path)
    model = blob["model"] if isinstance(blob, dict) else blob
    _CACHE["model"] = model
    _CACHE["path"] = str(path)
    return model


def predict_proba_from_features(
    features: Sequence[float],
    path: str | Path | None = None,
) -> Stage1Prediction | None:
    model = load_model(path)
    if model is None:
        return None
    x = np.asarray([list(features)], dtype=np.float64)
    proba_row = model.predict_proba(x)[0]
    classes = [str(c) for c in model.classes_]
    proba = {c: float(p) for c, p in zip(classes, proba_row)}
    label = max(proba, key=proba.get)
    return Stage1Prediction(label=label, proba=proba, features=list(features))


def predict_scaffold(
    scaffold: StructuredNoduleScaffold,
    path: str | Path | None = None,
) -> Stage1Prediction | None:
    return predict_proba_from_features(features_from_scaffold(scaffold), path=path)


def predict_from_case_parts(
    report: str,
    image_path: Path | None,
    mask_path: Path | None,
    path: str | Path | None = None,
) -> tuple[Stage1Prediction | None, dict[str, float]]:
    """Return (prediction, mask_stats) for use during scaffold build."""
    td = parse_density_from_text(report)
    soft = parse_soft_signs(report)
    absences = parse_absences(report)
    _has, frac, _note, st = probe_mask_solid_core(
        image_path, mask_path, min_gap=0.0, min_solid_frac=0.0
    )
    gap = float(st.get("gap") or 0.0)
    feats = feature_vector(
        text_density=td,
        soft_signs=soft,
        absences=absences,
        mask_frac=float(frac or 0.0),
        mask_gap=gap,
    )
    return predict_proba_from_features(feats, path=path), {
        "mask_solid_frac": float(frac or 0.0),
        "mask_solid_gap": gap,
        "text_density": td,
    }
