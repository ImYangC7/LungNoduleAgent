"""Decision-axis knowledge base (RIDE organ-level retrieval analog).

Chunks are tagged by control axis. Stage-III forbids numeric size (mm/cm);
rules use density / qualitative solid presence / soft features / absence only.

  * density_axis      — pure GGN vs part-solid vs solid
  * solid_presence_axis — solid absent vs present (no millimetre thresholds)
  * soft_features_axis — spiculation etc. (supporting only)
  * absence_axis      — absences as positive evidence / overcall traps

RAG is issued **once per decision axis** (separate query + filter per axis),
not as a single mixed query with post-hoc balancing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

from lung_agents.graphrag.retriever import RetrievedChunk


AXES = (
    "density_axis",
    "solid_presence_axis",
    "soft_features_axis",
    "absence_axis",
)

# Per-axis query stems mixed with the caller's case-focused query.
_AXIS_QUERY_STEMS: dict[str, str] = {
    "density_axis": (
        "density axis: pure ground-glass vs part-solid vs solid nodule; "
        "controlling density rule AIS MIA IAC"
    ),
    "solid_presence_axis": (
        "solid presence axis: solid component absent vs present; "
        "part-solid morphology MIA versus IAC without millimetre size"
    ),
    "soft_features_axis": (
        "soft features axis: spiculation lobulation pleural indentation "
        "vascular convergence supporting only; must not override density"
    ),
    "absence_axis": (
        "absence axis: absence-as-evidence overcall traps; "
        "pure GGN with soft signs still AIS; evidence hierarchy"
    ),
}


def build_axis_query(
    axis: str,
    base_query: str = "",
    facts: Mapping[str, Any] | None = None,
) -> str:
    """Build a focused RAG query for one decision axis.

    ``facts`` may include keys from STRUCTURED_FACTS
    (``density``, ``soft_signs``, ``absences``, …).
    """
    stem = _AXIS_QUERY_STEMS.get(axis, axis.replace("_", " "))
    parts: list[str] = [stem]
    if facts:
        dens = facts.get("density")
        if dens and axis in ("density_axis", "solid_presence_axis", "absence_axis"):
            parts.append(f"case density={dens}")
        soft = facts.get("soft_signs")
        if soft and axis == "soft_features_axis":
            if isinstance(soft, (list, tuple)):
                soft = ", ".join(str(s) for s in soft)
            if soft:
                parts.append(f"case soft_signs={soft}")
        absences = facts.get("absences")
        if absences and axis == "absence_axis":
            if isinstance(absences, (list, tuple)):
                absences = ", ".join(str(a) for a in absences)
            if absences:
                parts.append(f"case absences={absences}")
    bq = (base_query or "").strip()
    if bq:
        parts.append(bq)
    return " | ".join(parts)


def build_all_axis_queries(
    base_query: str = "",
    facts: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Return ``{axis: query}`` for every decision axis."""
    return {ax: build_axis_query(ax, base_query, facts) for ax in AXES}


def _facts_from_filters(filters: dict[str, Any] | None) -> dict[str, Any] | None:
    if not filters:
        return None
    facts: dict[str, Any] = {}
    for key in ("density", "soft_signs", "absences", "lobe"):
        if key in filters and filters[key] is not None:
            facts[key] = filters[key]
    # Nested ``facts`` dict allowed: filters={"facts": {...}, "axis": ...}
    nested = filters.get("facts")
    if isinstance(nested, dict):
        facts.update(nested)
    return facts or None


@dataclass(frozen=True)
class _RuleChunk:
    chunk_id: str
    axis: str
    text: str
    labels: tuple[str, ...]
    keywords: tuple[str, ...]


def _default_chunks() -> list[_RuleChunk]:
    return [
        _RuleChunk(
            chunk_id="rule::density::R1",
            axis="density_axis",
            labels=("AIS",),
            keywords=("pure", "ground-glass", "ggn", "no solid", "density", "ais"),
            text=(
                "DECISION RULE R1 — density axis (controlling)\n"
                "INPUT: density = pure_ground_glass AND solid component absent "
                "AND fewer than 2 invasive soft signs.\n"
                "→ AIS\n"
                "Justification: absence of any solid component is controlling "
                "for the AIS default.\n"
                "ESCAPE to R1b: if ≥2 of {spiculation, lobulation, pleural "
                "indentation, vascular convergence} are present → lean MIA "
                "(never IAC without solid component).\n"
                "ESCAPE to part_solid/solid only if STRUCTURED_FACTS density "
                "says so (including mask solid-core upgrades).\n"
                "SIZE POLICY: use STRUCTURED_FACTS diameters when listed; "
                "never invent mm/cm."
            ),
        ),
        _RuleChunk(
            chunk_id="rule::density::R1b",
            axis="density_axis",
            labels=("MIA", "AIS"),
            keywords=(
                "r1b", "soft cluster", "mia", "pure", "ground-glass",
                "spiculation", "lobulation", "pleural",
            ),
            text=(
                "DECISION RULE R1b — pure GGN with soft-sign cluster\n"
                "INPUT: density = pure_ground_glass AND solid component absent "
                "AND ≥2 invasive soft signs (spiculation, lobulation, pleural "
                "indentation/retraction, vascular convergence).\n"
                "→ Prefer MIA over AIS.\n"
                "Justification: histologically MIA often appears as a "
                "radiologic pure GGN; a cluster of invasive soft morphology "
                "raises the prior for microinvasion without proving frank "
                "invasion.\n"
                "HARD STOP: soft-sign cluster must NOT upgrade to IAC while "
                "solid component remains absent.\n"
                "SIZE POLICY: use STRUCTURED_FACTS diameters when listed; "
                "never invent mm/cm."
            ),
        ),
        _RuleChunk(
            chunk_id="rule::density::R4",
            axis="density_axis",
            labels=("IAC",),
            keywords=("solid", "predominantly", "density", "iac", "mass"),
            text=(
                "DECISION RULE R4 — density axis (controlling)\n"
                "INPUT: density = solid (or predominantly solid).\n"
                "→ IAC\n"
                "Justification: a solid nodule maps to invasive adenocarcinoma "
                "on the radiology-to-histology mapping used here.\n"
                "ESCAPE: none on the density axis; soft features confirmatory only.\n"
                "SIZE POLICY: use STRUCTURED_FACTS diameters when listed; "
                "never invent mm/cm."
            ),
        ),
        _RuleChunk(
            chunk_id="rule::solid::R2",
            axis="solid_presence_axis",
            labels=("MIA", "IAC"),
            keywords=("part-solid", "part_solid", "solid component", "mia", "iac"),
            text=(
                "DECISION RULE R2 — part-solid (size-aware when available)\n"
                "INPUT: density = part_solid.\n"
                "When STRUCTURED_FACTS lists long_diameter_mm and "
                "solid_component_mm: use IASLC-style thresholds "
                "(solid ≤5 mm and total ≤30 mm → MIA; else IAC).\n"
                "When sizes are absent: choose MIA vs IAC by morphology only.\n"
                "Default lean MIA when only margin soft signs are present "
                "(spiculation / lobulation / pleural indentation).\n"
                "Lean IAC when frank invasive soft markers cluster "
                "(vascular convergence / air bronchogram / fibrous cord / "
                "cavity), especially together with margin signs.\n"
                "Do NOT invent solid_component_mm or total diameter."
            ),
        ),
        _RuleChunk(
            chunk_id="rule::soft::supporting_only",
            axis="soft_features_axis",
            labels=("AIS", "MIA", "IAC"),
            keywords=(
                "spiculation", "lobulation", "pleural", "vascular", "soft",
                "margin", "supporting",
            ),
            text=(
                "SOFT FEATURES — supporting axis (AIS↔MIA only on pure GGN)\n"
                "Spiculation, lobulation, pleural indentation/retraction, "
                "vascular convergence:\n"
                "  * On pure_ground_glass: ≥2 such signs → apply R1b lean MIA; "
                "  still MUST NOT jump to IAC without solid component.\n"
                "  * On part_solid/solid: may raise confidence WITHIN the "
                "  density-implied class; must NOT invent size numbers.\n"
                "A single soft sign on pure GGN does not by itself force MIA."
            ),
        ),
        _RuleChunk(
            chunk_id="rule::absence::overcall_trap",
            axis="absence_axis",
            labels=("AIS", "MIA"),
            keywords=(
                "absence", "no solid", "overcall", "pure ggn", "ground-glass",
                "missing", "not described",
            ),
            text=(
                "ABSENCE-AS-EVIDENCE / OVERCALL TRAPS\n"
                "A. Soft signs in a pure GGN do NOT mandate IAC — use R1 "
                "(AIS) or R1b (MIA lean if ≥2 soft signs); never IAC without "
                "solid component.\n"
                "B. Report says 'ground-glass' without part-solid/solid/"
                "consolidation/mass → start as pure ground-glass, but accept "
                "STRUCTURED_FACTS if mask solid-core upgraded density to "
                "part_solid.\n"
                "C. Evidence hierarchy: density > solid presence / listed "
                "diameters > soft features (R1b AIS↔MIA only). Never invent "
                "millimetre sizes not listed in STRUCTURED_FACTS."
            ),
        ),
        _RuleChunk(
            chunk_id="rule::absence::hierarchy",
            axis="absence_axis",
            labels=("AIS", "MIA", "IAC"),
            keywords=("hierarchy", "priority", "controlling", "axis", "rule"),
            text=(
                "HIERARCHY OF EVIDENCE (must follow in order)\n"
                "1. Density / presence vs absence of solid component.\n"
                "2. For part-solid: use STRUCTURED_FACTS diameters when "
                "listed (IASLC thresholds); else qualitative morphology.\n"
                "3. Soft margin features (confidence only; never override 1).\n"
                "When STRUCTURED_FACTS conflict with free-text hedging, "
                "STRUCTURED_FACTS win.\n"
                "SIZE POLICY: quote listed diameters; never invent sizes."
            ),
        ),
    ]


class DecisionAxisRetriever:
    """Lexical retriever over decision-rule chunks; queries run per axis."""

    name = "decision_axis"

    def __init__(self, chunks: list[_RuleChunk] | None = None):
        self._chunks = list(chunks or _default_chunks())

    def _score_chunks(
        self,
        query: str,
        *,
        axis_filter: str | None = None,
        label_filter: str | None = None,
    ) -> list[tuple[float, _RuleChunk]]:
        q = (query or "").lower()
        tokens = set(re.findall(r"[a-z0-9_≤≥<>+\-]+", q))
        scored: list[tuple[float, _RuleChunk]] = []
        for ch in self._chunks:
            if axis_filter and ch.axis != axis_filter:
                continue
            if label_filter and label_filter not in ch.labels:
                continue
            score = 0.0
            for kw in ch.keywords:
                if kw.lower() in q:
                    score += 2.0
            score += 0.5 * len(tokens & {k.lower() for k in ch.keywords})
            # Prefer in-axis hits even with a weak lexical match.
            score += 0.5 if axis_filter else 0.1
            scored.append((score, ch))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored

    def retrieve_axis(
        self,
        axis: str,
        query: str,
        top_k: int = 2,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve for a single decision axis with an axis-specific query."""
        if axis not in AXES:
            return []
        label_filter = None
        if filters:
            label_filter = filters.get("label") or filters.get("class")
        facts = _facts_from_filters(filters)
        axis_q = build_axis_query(axis, query, facts)
        scored = self._score_chunks(
            axis_q, axis_filter=axis, label_filter=label_filter
        )
        out: list[RetrievedChunk] = []
        for score, ch in scored[: max(1, top_k)]:
            out.append(
                RetrievedChunk(
                    chunk_id=ch.chunk_id,
                    text=ch.text,
                    score=float(score),
                    source="decision_axis_kb",
                    entities=list(ch.labels),
                    metadata={
                        "axis": ch.axis,
                        "labels": list(ch.labels),
                        "axis_query": axis_q,
                    },
                )
            )
        return out

    def retrieve_per_axis(
        self,
        query: str,
        top_k_per_axis: int = 2,
        filters: dict[str, Any] | None = None,
        axes: tuple[str, ...] | None = None,
    ) -> list[RetrievedChunk]:
        """Issue one RAG query per decision axis and concatenate hits."""
        target = axes or AXES
        out: list[RetrievedChunk] = []
        seen: set[str] = set()
        for axis in target:
            for ch in self.retrieve_axis(
                axis, query, top_k=top_k_per_axis, filters=filters
            ):
                if ch.chunk_id in seen:
                    continue
                seen.add(ch.chunk_id)
                out.append(ch)
        return out

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Default: per-axis RAG. Pass ``filters.axis`` to restrict to one axis."""
        axis_filter = None
        label_filter = None
        if filters:
            axis_filter = filters.get("axis") or filters.get("decision_axis")
            label_filter = filters.get("label") or filters.get("class")

        if axis_filter:
            # Single-axis mode (judge explicitly chose one axis).
            return self.retrieve_axis(
                str(axis_filter),
                query,
                top_k=top_k,
                filters=filters,
            )

        # Fan-out: at least 1 hit per axis, then fill remaining budget.
        n_axes = len(AXES)
        per = max(1, top_k // n_axes)
        hits = self.retrieve_per_axis(
            query, top_k_per_axis=per, filters=filters
        )
        if len(hits) >= top_k:
            return hits[:top_k]

        # Fill leftover slots with globally best remaining chunks (still
        # scored with the caller's base query, not mixed across axes blindly).
        facts = _facts_from_filters(filters)
        # Use density-axis stem + base as a mild global ranking signal.
        fill_q = build_axis_query("density_axis", query, facts)
        scored = self._score_chunks(fill_q, label_filter=label_filter)
        seen = {c.chunk_id for c in hits}
        for score, ch in scored:
            if len(hits) >= top_k:
                break
            if ch.chunk_id in seen:
                continue
            seen.add(ch.chunk_id)
            hits.append(
                RetrievedChunk(
                    chunk_id=ch.chunk_id,
                    text=ch.text,
                    score=float(score),
                    source="decision_axis_kb",
                    entities=list(ch.labels),
                    metadata={
                        "axis": ch.axis,
                        "labels": list(ch.labels),
                        "axis_query": fill_q,
                    },
                )
            )
        return hits[:top_k]


class CompositeRetriever:
    """Per-axis RAG over decision-axis KB ∪ optional primary backend."""

    name = "composite"

    def __init__(
        self,
        primary: Any | None = None,
        axis_kb: DecisionAxisRetriever | None = None,
        axis_slots: int = 4,
        primary_per_axis: int = 1,
    ):
        self.primary = primary
        self.axis_kb = axis_kb or DecisionAxisRetriever()
        self.axis_slots = axis_slots
        self.primary_per_axis = primary_per_axis

    def _primary_axis_hits(
        self,
        axis: str,
        query: str,
        top_k: int,
        filters: dict[str, Any] | None,
    ) -> list[RetrievedChunk]:
        if (
            top_k <= 0
            or self.primary is None
            or getattr(self.primary, "name", "") == "null"
        ):
            return []
        facts = _facts_from_filters(filters)
        axis_q = build_axis_query(axis, query, facts)
        try:
            hits = self.primary.retrieve(
                axis_q, top_k=top_k, filters=filters
            )
        except Exception:
            return []
        out: list[RetrievedChunk] = []
        for ch in hits:
            meta = dict(ch.metadata or {})
            meta.setdefault("axis", axis)
            meta.setdefault("axis_query", axis_q)
            out.append(
                RetrievedChunk(
                    chunk_id=ch.chunk_id,
                    text=ch.text,
                    score=ch.score,
                    source=ch.source,
                    entities=list(ch.entities or []),
                    metadata=meta,
                )
            )
        return out

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        axis_filter = None
        if filters:
            axis_filter = filters.get("axis") or filters.get("decision_axis")

        # Single-axis path.
        if axis_filter:
            axis = str(axis_filter)
            axis_k = min(self.axis_slots, top_k)
            axis_hits = self.axis_kb.retrieve_axis(
                axis, query, top_k=axis_k, filters=filters
            )
            remaining = max(0, top_k - len(axis_hits))
            primary_hits = self._primary_axis_hits(
                axis, query, remaining, filters
            )
            seen: set[str] = set()
            out: list[RetrievedChunk] = []
            for ch in axis_hits + primary_hits:
                if ch.chunk_id in seen:
                    continue
                seen.add(ch.chunk_id)
                out.append(ch)
            return out[:top_k]

        # Default: one RAG query per decision axis.
        n_axes = len(AXES)
        axis_budget = min(self.axis_slots, top_k)
        per_axis_rule = max(1, axis_budget // n_axes)
        remaining_budget = max(0, top_k - axis_budget)
        per_axis_primary = (
            max(self.primary_per_axis, remaining_budget // n_axes)
            if remaining_budget or self.primary_per_axis
            else 0
        )

        out: list[RetrievedChunk] = []
        seen: set[str] = set()
        for axis in AXES:
            for ch in self.axis_kb.retrieve_axis(
                axis, query, top_k=per_axis_rule, filters=filters
            ):
                if ch.chunk_id in seen:
                    continue
                seen.add(ch.chunk_id)
                out.append(ch)
            if per_axis_primary > 0:
                for ch in self._primary_axis_hits(
                    axis, query, per_axis_primary, filters
                ):
                    if ch.chunk_id in seen:
                        continue
                    seen.add(ch.chunk_id)
                    out.append(ch)
            if len(out) >= top_k:
                break
        return out[:top_k]
