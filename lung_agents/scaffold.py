"""Structured nodule scaffold (RIDE-style Stage-I facts).

Critical AIS / MIA / IAC inputs are kept as an explicit, auditable object
rather than hoping they survive free-text report paraphrasing. Downstream
agents must treat scaffold fields as hard case facts; the natural-language
report is descriptive context only.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal

Density = Literal[
    "pure_ground_glass",
    "part_solid",
    "solid",
    "unknown",
]


@dataclass
class DecisionDriver:
    """One field-level justification for a diagnosis."""

    field: str
    value: Any
    rule: str
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StructuredNoduleScaffold:
    """Case-specific structured impression scaffold.

    When diameters are available (``include_size=True``, default), they are
    shown in STRUCTURED_FACTS for Stage-III. Soft signs still must not invent
    sizes that are not listed.
    """

    case_id: str
    density: Density = "unknown"
    lobe: str | None = None
    long_diameter_mm: float | None = None
    short_diameter_mm: float | None = None
    solid_component_mm: float | None = None
    solid_component_source: str | None = None  # report | mask | inferred | None
    soft_signs: list[str] = field(default_factory=list)
    absences: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    # Stage-I extras (not shown as mm; used by classifier / causal surrogate)
    text_density: Density | None = None
    mask_solid_frac: float | None = None
    mask_solid_gap: float | None = None
    stage1_label: str | None = None
    stage1_proba: dict[str, float] = field(default_factory=dict)
    # When False (--no-stage1-prior), do not emit any AIS/MIA/IAC prior
    # (neither the ML classifier nor the R1/R2/R4 hand-rule fallback).
    allow_label_prior: bool = True

    # ── derived helpers ────────────────────────────────────────────────

    @property
    def total_size_mm(self) -> float | None:
        return self.long_diameter_mm

    def suggested_rule(self) -> tuple[str | None, str]:
        """Map scaffold → (label, rule_id).

        Prefer the train-fit Stage-I classifier when available; fall back to
        R1/R1b/R2/R4 hand rules. Disabled entirely when allow_label_prior
        is False (ablation: no premature classification).
        """
        if not self.allow_label_prior:
            return None, "label_prior_disabled"

        if self.stage1_label in ("AIS", "MIA", "IAC"):
            conf = 0.0
            if self.stage1_proba:
                conf = float(self.stage1_proba.get(self.stage1_label, 0.0))
            return self.stage1_label, f"stage1_clf_{self.stage1_label}@{conf:.2f}"

        dens = self.density
        if dens == "pure_ground_glass":
            invasive = {
                "spiculation",
                "lobulation",
                "pleural_indentation",
                "vascular_convergence",
            }
            if len(set(self.soft_signs) & invasive) >= 2:
                return "MIA", "R1b_soft_cluster_mia_lean"
            return "AIS", "R1"
        if dens == "solid":
            return "IAC", "R4"
        if dens == "part_solid":
            # IASLC-style when diameters are available (mm).
            total = self.long_diameter_mm
            solid = self.solid_component_mm
            if total is not None and solid is not None:
                if solid <= 5.0 and total <= 30.0:
                    return "MIA", "R2_size_solid_le_5mm"
                return "IAC", "R2_size_solid_gt_5mm_or_large"
            if total is not None and total > 30.0:
                return "IAC", "R2_size_total_gt_30mm"
            lean = morphology_lean_part_solid(self)
            if lean:
                return lean, f"R2_morphology_lean_{lean}"
            return None, "part_solid_no_size"
        return None, "density_unknown"

    def drivers_for(self, label: str | None) -> list[DecisionDriver]:
        """Deterministic field-level drivers for a committed label."""
        if not label:
            return []
        suggested, rule = self.suggested_rule()
        drivers: list[DecisionDriver] = [
            DecisionDriver(
                field="density",
                value=self.density,
                rule=rule if suggested == label else "reported",
                note="controlling axis",
            )
        ]
        if self.long_diameter_mm is not None or self.solid_component_mm is not None:
            drivers.append(
                DecisionDriver(
                    field="size",
                    value={
                        "long_diameter_mm": self.long_diameter_mm,
                        "short_diameter_mm": self.short_diameter_mm,
                        "solid_component_mm": self.solid_component_mm,
                    },
                    rule=rule if suggested == label else "reported",
                    note="from JSONL / report; do not invent",
                )
            )
        if self.soft_signs:
            drivers.append(
                DecisionDriver(
                    field="soft_signs",
                    value=list(self.soft_signs),
                    rule="supporting_only",
                    note="must not override density; do not invent sizes",
                )
            )
        if suggested and suggested != label:
            drivers.append(
                DecisionDriver(
                    field="label_vs_scaffold_rule",
                    value={"scaffold_suggests": suggested, "chosen": label},
                    rule="override",
                    note="chosen label differs from scaffold rule mapping",
                )
            )
        return drivers

    def to_prompt_block(self) -> str:
        """Hard-constraint block for judges (includes size when available)."""
        lines = [
            "[STRUCTURED_FACTS — HARD CONSTRAINTS]",
            "These fields are authoritative case facts. You MUST NOT invent,",
            "override, or contradict them. The free-text [Report] is descriptive",
            "context only; if report language conflicts with STRUCTURED_FACTS,",
            "STRUCTURED_FACTS win.",
            "",
            "SIZE POLICY: Use long/short diameter and solid-component values",
            "listed below when present. Do NOT invent or estimate sizes that",
            "are not listed. Cite STRUCTURED_FACTS sizes in Drivers when used.",
            "",
            f"  case_id: {self.case_id}",
            f"  density: {self.density}",
        ]
        if self.lobe:
            lines.append(f"  lobe: {self.lobe}")
        if self.long_diameter_mm is not None:
            lines.append(
                f"  long_diameter_mm: {self.long_diameter_mm:.1f} "
                f"({self.long_diameter_mm / 10.0:.2f} cm)"
            )
        if self.short_diameter_mm is not None:
            lines.append(
                f"  short_diameter_mm: {self.short_diameter_mm:.1f} "
                f"({self.short_diameter_mm / 10.0:.2f} cm)"
            )
        if self.density == "pure_ground_glass":
            lines.append("  solid_component: absent")
        elif self.density == "solid":
            if self.solid_component_mm is not None:
                lines.append(
                    f"  solid_component_mm: {self.solid_component_mm:.1f} "
                    "(lesion is solid)"
                )
            else:
                lines.append("  solid_component: present (lesion is solid)")
        elif self.density == "part_solid":
            if self.solid_component_mm is not None:
                lines.append(
                    f"  solid_component_mm: {self.solid_component_mm:.1f} "
                    f"(source={self.solid_component_source or 'unknown'})"
                )
            else:
                lines.append(
                    "  solid_component: present (unquantified)"
                )
        else:
            lines.append("  solid_component: unknown")
        lines.append(
            "  soft_signs: "
            + (", ".join(self.soft_signs) if self.soft_signs else "none listed")
        )
        if self.absences:
            lines.append("  absences (positive evidence): " + ", ".join(self.absences))

        suggested, rule = self.suggested_rule()
        lines.append("")
        if not self.allow_label_prior:
            lines.append(
                "  Label prior: disabled (ablation). Do not assume AIS/MIA/IAC "
                "from density rules; decide from STRUCTURED_FACTS + image."
            )
        elif self.stage1_label and self.stage1_proba:
            parts = ", ".join(
                f"{k}={self.stage1_proba.get(k, 0):.2f}"
                for k in ("AIS", "MIA", "IAC")
            )
            lines.append(
                f"  Stage-I classifier prior: {self.stage1_label} "
                f"({parts}; source={rule}). This is the default starting "
                "label — keep it unless the CT image clearly contradicts "
                "it. Soft signs alone never force IAC on pure_ground_glass."
            )
        elif suggested:
            lines.append(
                f"  Scaffold suggested label: {suggested} ({rule}). "
                "Use as a weak prior; confirm against the image."
            )
        else:
            lines.append(
                f"  Scaffold suggested label: inconclusive ({rule})."
            )
        lines.append(
            "Do NOT apply memorised R1/R1b/R2/R4 decision-rule tables. "
            "Cite STRUCTURED_FACTS fields"
            + (
                " and the Stage-I prior in Drivers; "
                if self.allow_label_prior
                else " in Drivers; "
            )
            + "never invent size numbers."
        )
        if self.notes:
            lines.append("")
            lines.append("Notes:")
            for n in self.notes:
                lines.append(f"  - {n}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        suggested, rule = self.suggested_rule()
        d["suggested_label"] = suggested
        d["suggested_rule"] = rule
        return d


_INVASIVE_MARGIN_SOFT = frozenset(
    {"spiculation", "lobulation", "pleural_indentation"}
)
_INVASIVE_STRONG_SOFT = frozenset(
    {
        "vascular_convergence",
        "air_bronchogram",
        "fibrous_cord_extension",
        "cavity",
    }
)
_INDOLENT_ABSENCE = frozenset(
    {
        "smooth_sharp_interface",
        "no_air_bronchogram",
        "no_cavity",
        "no_adjacent_changes",
    }
)


def morphology_lean_part_solid(scaffold: "StructuredNoduleScaffold") -> str | None:
    """R2 surrogate: lean MIA vs IAC from soft signs / absences / mask frac.

    Subtle part-solid defaults toward MIA. Frank invasive soft markers or a
    large mask solid-core fraction are required to lean IAC.
    """
    soft = set(scaffold.soft_signs)
    margin_n = len(soft & _INVASIVE_MARGIN_SOFT)
    strong_n = len(soft & _INVASIVE_STRONG_SOFT)
    indolent_n = len(set(scaffold.absences) & _INDOLENT_ABSENCE)
    frac = float(getattr(scaffold, "mask_solid_frac", None) or 0.0)

    if frac >= 0.30 and (strong_n >= 1 or margin_n >= 2):
        return "IAC"
    if strong_n >= 2 or (strong_n >= 1 and margin_n >= 2):
        return "IAC"
    if indolent_n >= 1 and strong_n == 0 and frac < 0.25:
        return "MIA"
    if margin_n >= 1 or strong_n == 1:
        return "MIA"
    if frac >= 0.25:
        return "IAC"
    if frac >= 0.08 or indolent_n or margin_n:
        return "MIA"
    return None


# ── Parsing helpers ────────────────────────────────────────────────────

_LOBE_RE = re.compile(
    r"(?:lung\s*lobe|in\s+the)\s*[: ]\s*"
    r"(left|right)\s+"
    r"(upper|middle|lower)\s*(?:lobe)?",
    re.IGNORECASE,
)
_DENSITY_TABULAR_RE = re.compile(
    r"density\s*:\s*(part-?\s*solid|ground[-\s]?glass|pure\s+ground[-\s]?glass|"
    r"solid|mixed)",
    re.IGNORECASE,
)
_SIZE_RE = re.compile(
    r"long\s*diameter\s*:?\s*([\d.,]+)\s*cm\s*,\s*"
    r"short\s*diameter\s*:?\s*([\d.,]+)\s*cm",
    re.IGNORECASE,
)
_SIZE_SENTENCE_RE = re.compile(
    r"nodule\s+size\s*:\s*long\s+diameter\s+([\d.,]+)\s*cm\s*,\s*"
    r"short\s+diameter\s+([\d.,]+)\s*cm",
    re.IGNORECASE,
)

_SOFT_SIGN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("spiculation", re.compile(r"\bspiculat", re.I)),
    ("lobulation", re.compile(r"\blobulat", re.I)),
    ("pleural_indentation", re.compile(r"pleural\s+(indent|retract)", re.I)),
    ("vascular_convergence", re.compile(r"vascular\s+convergence", re.I)),
    ("air_bronchogram", re.compile(r"air\s+bronchogram", re.I)),
    ("fibrous_cord_extension", re.compile(r"fibrous[-\s]?cord", re.I)),
    ("cavity", re.compile(r"\bcavity\b", re.I)),
]

_ABSENCE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("no_air_bronchogram", re.compile(r"no\s+air\s+bronchogram", re.I)),
    (
        "no_cavity",
        re.compile(r"no\s+cavity|no\s+air\s+bronchogram\s+or\s+cavity", re.I),
    ),
    ("smooth_sharp_interface", re.compile(r"smooth\s+and\s+sharp", re.I)),
    ("no_adjacent_changes", re.compile(r"no\s+adjacent\s+changes", re.I)),
]


def _to_float(text: str) -> float | None:
    try:
        return float(text.replace(",", "."))
    except ValueError:
        return None


def _cm_to_mm(cm: float | None) -> float | None:
    return None if cm is None else round(cm * 10.0, 2)


def normalize_density(raw: str | None) -> Density:
    if not raw:
        return "unknown"
    t = raw.lower().strip().replace("_", " ").replace("-", " ")
    t = re.sub(r"\s+", " ", t)
    if "part solid" in t or t == "mixed":
        return "part_solid"
    if "ground glass" in t or "ggn" == t or "pure ground glass" in t:
        return "pure_ground_glass"
    if re.search(r"\bsolid\b", t) and "part" not in t and "ground" not in t:
        return "solid"
    return "unknown"


def parse_density_from_text(text: str) -> Density:
    m = _DENSITY_TABULAR_RE.search(text or "")
    if m:
        return normalize_density(m.group(1))
    t = (text or "").lower()
    # Prefer explicit phrases; order matters.
    if re.search(r"\bpart[-\s]?solid\b", t) or re.search(r"\bmixed\b", t):
        return "part_solid"
    if re.search(r"\bground[-\s]?glass\b", t) or re.search(r"\bggn\b", t):
        return "pure_ground_glass"
    if re.search(r"\bpredominantly\s+solid\b", t) or re.search(
        r"\bthere is a solid\b", t
    ):
        return "solid"
    if re.search(r"\bsolid\s+(?:irregular|round|oval)?\s*nodule\b", t):
        return "solid"
    return "unknown"


def parse_lobe_from_text(text: str) -> str | None:
    m = _LOBE_RE.search(text or "")
    if not m:
        return None
    return f"{m.group(1).lower()} {m.group(2).lower()}"


def parse_size_cm_from_text(text: str) -> tuple[float | None, float | None]:
    for pattern in (_SIZE_SENTENCE_RE, _SIZE_RE):
        m = pattern.search(text or "")
        if not m:
            continue
        ld, sd = _to_float(m.group(1)), _to_float(m.group(2))
        if ld is None or sd is None:
            continue
        if not (0 < sd <= ld <= 30):
            continue
        return ld, sd
    return None, None


_SIZE_STRIP_RE = re.compile(
    r"(?:\.?\s*)?(?:Nodule size:\s*)?"
    r"long\s*diameter\s*:?\s*[\d.,]+\s*cm\s*,\s*"
    r"short\s*diameter\s*:?\s*[\d.,]+\s*cm\.?",
    re.IGNORECASE,
)


def strip_size_from_report(text: str) -> str:
    """Remove tabular-derived size sentences from a free-text report."""
    cleaned = _SIZE_STRIP_RE.sub("", text or "")
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r" {2,}", " ", cleaned)
    return cleaned.strip(" \t\n,;")


def parse_soft_signs(text: str) -> list[str]:
    t = text or ""
    lowered = t.lower()
    # Global absence phrases that invalidate specific soft signs.
    negated = set()
    if re.search(r"no\s+air\s+bronchogram", lowered):
        negated.add("air_bronchogram")
    if re.search(r"no\s+cavity", lowered) or re.search(
        r"no\s+air\s+bronchogram\s+or\s+cavity", lowered
    ):
        negated.add("cavity")
    out: list[str] = []
    for name, pat in _SOFT_SIGN_PATTERNS:
        if name in negated:
            continue
        for m in pat.finditer(t):
            start = max(0, m.start() - 24)
            window = lowered[start : m.start()]
            if re.search(r"\b(no|without|absent|lack(?:ing)?)\b", window):
                continue
            out.append(name)
            break
    return out


def parse_absences(text: str) -> list[str]:
    t = text or ""
    return [name for name, pat in _ABSENCE_PATTERNS if pat.search(t)]


def estimate_solid_mm_from_mask(
    image_path: Path | None,
    mask_path: Path | None,
    long_diameter_mm: float | None,
    density: Density,
) -> tuple[float | None, str | None, str | None]:
    """Heuristic solid-component size from 8-bit crop + binary mask.

    Returns ``(solid_mm, source, note)``. Pure GGN → 0 mm without looking
    at intensities (GGN crops still have intensity variation that is not a
    true solid core). Solid lesions → ≈ total long axis. Part-solid uses
    a bright-core fraction inside the mask scaled by total diameter.
    """
    if density == "pure_ground_glass":
        return 0.0, "inferred", "pure_ground_glass → solid_component_mm=0"
    if density == "solid" and long_diameter_mm is not None:
        return (
            round(long_diameter_mm, 2),
            "inferred",
            "solid density → solid_component_mm ≈ total long axis",
        )
    if image_path is None or mask_path is None:
        return None, None, "mask/image unavailable"
    if not image_path.exists() or not mask_path.exists():
        return None, None, "mask/image path missing on disk"
    if long_diameter_mm is None or long_diameter_mm <= 0:
        return None, None, "need long_diameter_mm to scale solid core"

    has_core, solid_frac, note, _ = probe_mask_solid_core(image_path, mask_path)
    if not has_core:
        if density == "part_solid":
            return None, None, note
        return 0.0, "mask", note

    solid_mm = round(long_diameter_mm * (solid_frac ** 0.5), 2)
    return (
        solid_mm,
        "mask",
        f"{note}, scaled from long axis → solid_mm={solid_mm}",
    )


def probe_mask_solid_core(
    image_path: Path | None,
    mask_path: Path | None,
    *,
    min_gap: float = 14.0,
    min_solid_frac: float = 0.08,
) -> tuple[bool, float, str, dict[str, float]]:
    """Detect a bright solid core inside the nodule mask (no mm required).

    Returns ``(has_core, solid_frac, note, stats)``. Used to upgrade
    text-parsed ``pure_ground_glass`` → ``part_solid`` when the crop shows
    a separable bright core — the main Stage-I fix for GGN-looking MIA.
    """
    empty_stats: dict[str, float] = {}
    if image_path is None or mask_path is None:
        return False, 0.0, "mask/image unavailable", empty_stats
    if not image_path.exists() or not mask_path.exists():
        return False, 0.0, "mask/image path missing on disk", empty_stats

    try:
        from PIL import Image
        import numpy as np
    except ImportError:
        return False, 0.0, "PIL/numpy not installed", empty_stats

    img = np.asarray(Image.open(image_path).convert("L"), dtype=np.float32)
    mask = np.asarray(Image.open(mask_path).convert("L")) > 0
    if int(mask.sum()) < 8:
        return False, 0.0, "mask too small", empty_stats

    fg = img[mask]
    p50 = float(np.percentile(fg, 50))
    p90 = float(np.percentile(fg, 90))
    gap = p90 - p50
    stats = {"p50": p50, "p90": p90, "gap": gap, "n_fg": float(mask.sum())}
    if gap < min_gap:
        return (
            False,
            0.0,
            f"low within-mask contrast (p90-p50={gap:.1f}<{min_gap})",
            stats,
        )

    thr = p50 + 0.55 * gap
    solid_frac = float((fg >= thr).mean())
    solid_frac = min(max(solid_frac, 0.0), 1.0)
    stats["thr"] = thr
    stats["solid_frac"] = solid_frac
    if solid_frac < min_solid_frac:
        return (
            False,
            solid_frac,
            f"solid_frac={solid_frac:.3f}<{min_solid_frac} (thr={thr:.1f})",
            stats,
        )
    return (
        True,
        solid_frac,
        f"solid core frac={solid_frac:.3f} (gap={gap:.1f}, thr={thr:.1f})",
        stats,
    )


def resolve_case_path(root: Path | None, name: str | None) -> Path | None:
    """Resolve ``root/name`` with case-insensitive fallback (Linux-safe)."""
    if root is None or not name:
        return None
    direct = root / name
    if direct.exists():
        return direct
    lower_name = name.lower()
    # Prefer exact lower match (dataset files are usually lowercase).
    candidate = root / lower_name
    if candidate.exists():
        return candidate
    # Last resort: scan directory once (cached by caller if needed).
    try:
        for p in root.iterdir():
            if p.name.lower() == lower_name:
                return p
    except OSError:
        return None
    return None


class TabularInfoIndex:
    """Optional case-insensitive lookup over ``tabular_info_eng.xlsx``."""

    def __init__(self, path: str | Path | None = None):
        self._by_id: dict[str, str] = {}
        if path is None:
            return
        path = Path(path)
        if not path.exists():
            return
        import pandas as pd

        df = pd.read_excel(path)
        if "num" not in df.columns or "gt" not in df.columns:
            return
        for n, g in zip(df["num"].astype(str), df["gt"].astype(str)):
            key = n.strip().lower()
            if key not in self._by_id:
                self._by_id[key] = g

    def get(self, case_id: str) -> str | None:
        return self._by_id.get(case_id.strip().lower())

    def __len__(self) -> int:
        return len(self._by_id)


def build_scaffold(
    case_id: str,
    report: str,
    *,
    long_diameter_cm: float | None = None,
    short_diameter_cm: float | None = None,
    image_path: Path | None = None,
    mask_path: Path | None = None,
    tabular_text: str | None = None,
    estimate_solid_from_mask: bool = False,
    include_size: bool = True,
    use_stage1_classifier_prior: bool = True,
) -> StructuredNoduleScaffold:
    """Assemble a scaffold from the free-text report (+ optional mask).

    By default ``include_size=True``: diameters from JSONL fields and/or
    size sentences in the caption are kept for Stage-III (IASLC size axes).
    Set ``include_size=False`` to strip numeric size (ablation).
    """
    sources: list[str] = []
    notes: list[str] = []

    # Never prefer Excel tabular rows for Stage-III; report caption only.
    if tabular_text:
        notes.append("tabular_text ignored (no tabular input policy)")
    primary = report or ""
    if report:
        sources.append("report")

    density = parse_density_from_text(primary)
    text_density: Density = density
    lobe = parse_lobe_from_text(primary)

    soft = parse_soft_signs(primary)
    absences = parse_absences(primary)

    # Always probe mask stats (for Stage-I classifier features).
    _has, mask_frac, _core_note, mask_stats = probe_mask_solid_core(
        image_path, mask_path, min_gap=0.0, min_solid_frac=0.0
    )
    mask_gap = float(mask_stats.get("gap") or 0.0)
    mask_frac_f = float(mask_frac or 0.0)

    # Conservative density repair: only upgrade text-GGN → part_solid when
    # the solid core is clear AND the case does not look indolent-AIS
    # (smooth sharp interface + sparse soft signs). Stricter than the raw
    # probe defaults so we do not erase true AIS.
    indolent_look = (
        "smooth_sharp_interface" in absences
        and len(
            set(soft)
            & {
                "spiculation",
                "lobulation",
                "pleural_indentation",
                "vascular_convergence",
                "air_bronchogram",
            }
        )
        <= 1
    )
    if (
        density == "pure_ground_glass"
        and image_path is not None
        and mask_path is not None
        and not indolent_look
        and mask_gap >= 18.0
        and mask_frac_f >= 0.18
    ):
        density = "part_solid"
        sources.append("density_from_mask_core")
        notes.append(
            f"text GGN upgraded to part_solid via mask solid core "
            f"(frac={mask_frac_f:.3f}, gap={mask_gap:.1f})"
        )

    ld_cm: float | None = None
    sd_cm: float | None = None
    if include_size:
        ld_cm, sd_cm = long_diameter_cm, short_diameter_cm
        if ld_cm is None or sd_cm is None:
            parsed_ld, parsed_sd = parse_size_cm_from_text(primary)
            if ld_cm is None:
                ld_cm = parsed_ld
            if sd_cm is None:
                sd_cm = parsed_sd
            if parsed_ld is not None:
                sources.append("size_from_text")
        else:
            sources.append("size_from_jsonl")
    else:
        notes.append("numeric size omitted (tabular-derived; not used as input)")

    solid_mm: float | None = None
    solid_src: str | None = None

    # Stage-III default: no numeric solid size. Pure GGN still records
    # solid_component_mm=0 internally for eval compatibility, but prompts
    # never show millimetres (see to_prompt_block).
    if density == "pure_ground_glass":
        solid_mm, solid_src = 0.0, "inferred"
        notes.append("pure_ground_glass → solid component absent (no mm shown)")
    elif include_size and density == "solid" and ld_cm is not None:
        solid_mm = _cm_to_mm(ld_cm)
        solid_src = "inferred"
        notes.append("solid density → solid_component_mm ≈ total long axis")
    elif include_size and estimate_solid_from_mask:
        solid_mm, solid_src, note = estimate_solid_mm_from_mask(
            image_path,
            mask_path,
            _cm_to_mm(ld_cm),
            density,
        )
        if note:
            notes.append(note)
        if solid_mm is not None:
            sources.append("solid_from_mask")
    elif density == "part_solid":
        notes.append("part_solid: solid present but unquantified (size policy)")
    elif density == "solid":
        notes.append("solid density: treat lesion as solid (no mm)")

    stage1_label: str | None = None
    stage1_proba: dict[str, float] = {}
    if use_stage1_classifier_prior:
        try:
            from lung_agents.stage1_classifier import (
                feature_vector,
                predict_proba_from_features,
            )

            feats = feature_vector(
                text_density=text_density,
                soft_signs=soft,
                absences=absences,
                mask_frac=mask_frac_f,
                mask_gap=mask_gap,
            )
            pred = predict_proba_from_features(feats)
            if pred is not None:
                stage1_label = pred.label
                stage1_proba = dict(pred.proba)
                sources.append("stage1_classifier")
                notes.append(
                    f"stage1 classifier prior={stage1_label} "
                    f"(AIS={stage1_proba.get('AIS', 0):.2f}, "
                    f"MIA={stage1_proba.get('MIA', 0):.2f}, "
                    f"IAC={stage1_proba.get('IAC', 0):.2f})"
                )
        except Exception as exc:  # noqa: BLE001 — classifier is optional
            notes.append(f"stage1 classifier unavailable: {type(exc).__name__}")
    else:
        notes.append(
            "label prior disabled (ablation): no stage1 classifier "
            "and no R1/R2/R4 suggested label"
        )

    return StructuredNoduleScaffold(
        case_id=case_id,
        density=density,
        lobe=lobe,
        long_diameter_mm=_cm_to_mm(ld_cm) if include_size else None,
        short_diameter_mm=_cm_to_mm(sd_cm) if include_size else None,
        solid_component_mm=solid_mm,
        solid_component_source=solid_src,
        soft_signs=soft,
        absences=absences,
        sources=sources,
        notes=notes,
        text_density=text_density,
        mask_solid_frac=mask_frac_f,
        mask_solid_gap=mask_gap,
        stage1_label=stage1_label,
        stage1_proba=stage1_proba,
        allow_label_prior=use_stage1_classifier_prior,
    )


def scaffolds_equal_enough(a: StructuredNoduleScaffold, b: StructuredNoduleScaffold) -> bool:
    """Test helper — compare clinically relevant fields."""
    return (
        a.density == b.density
        and a.long_diameter_mm == b.long_diameter_mm
        and a.solid_component_mm == b.solid_component_mm
    )


def summarize_scaffold_batch(scaffolds: Iterable[StructuredNoduleScaffold]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for s in scaffolds:
        counts[s.density] = counts.get(s.density, 0) + 1
    return counts
