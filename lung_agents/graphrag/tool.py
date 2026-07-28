"""GraphRAG search tool — exposed to judge agents via EasyAgent's ToolManager.

The tool itself is stateless; it forwards every call to whichever
:class:`~lung_agents.graphrag.retriever.Retriever` is currently held by
:mod:`lung_agents.graphrag.config`. That indirection lets the user swap
backends (null → embedding → real graph) at runtime without rebuilding
any agent.

Conventions
-----------
* By default the backend issues **one RAG query per decision axis**
  (density / solid_presence / soft_features / absence). Pass ``axis`` to
  restrict to a single axis.
* The tool returns a single string formatted as numbered chunks, grouped
  by axis when metadata carries ``axis``. Empty results return a clear
  "no hits" message rather than an exception, so the agent can react
  gracefully.
* If no retriever has been configured yet, the tool says so explicitly
  — the judge agent's prompt is instructed to fall back on its own
  reasoning in that case.
"""
from __future__ import annotations

import asyncio
from typing import Any

from easyagent.tool.manager import register_tool

from lung_agents.graphrag.config import get_retriever, is_configured
from lung_agents.graphrag.decision_axis_kb import AXES


@register_tool
class GraphRAGSearchTool:
    """Search the lung-nodule knowledge base for evidence.

    Each judge agent uses this tool to fetch authoritative snippets
    (definitions, criteria, prior cases, guideline excerpts) before
    committing to a JUDGEMENT. The arguments are intentionally narrow
    so the LLM cannot accidentally pass arbitrary kwargs to the
    backend.
    """

    name = "graphrag_search"
    type = "function"
    description = (
        "Search the curated lung-nodule knowledge base. By default the "
        "backend runs ONE focused RAG query PER decision axis "
        f"({', '.join(AXES)}) and returns axis-grouped evidence. "
        "Pass axis=... to query a single axis. Prefer case-focused "
        "queries from STRUCTURED_FACTS (density / soft signs / absences). "
        "filters.density / soft_signs / absences are OPTIONAL — the runtime "
        "auto-injects them from the case scaffold when omitted. "
        "Do not invent millimetre sizes; do not paste the whole report."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "Case-focused natural-language cue mixed into each "
                    "axis query. Examples: 'density=pure_ground_glass "
                    "spiculation present'; 'part-solid subtle solid core'."
                ),
            },
            "axis": {
                "type": "string",
                "enum": list(AXES),
                "description": (
                    "Optional. If set, run RAG for this decision axis only. "
                    "If omitted, query ALL decision axes separately."
                ),
            },
            "top_k": {
                "type": "integer",
                "description": (
                    "Maximum chunks to return (1-12). Default 8 when "
                    "querying all axes (≈2 per axis); default 3 for a "
                    "single axis."
                ),
            },
            "filters": {
                "type": "object",
                "description": (
                    "Optional metadata. Useful keys: density, soft_signs, "
                    "absences (STRUCTURED_FACTS), or nested facts={...}. "
                    "axis may also be set here; the top-level axis arg wins."
                ),
                "additionalProperties": True,
            },
        },
        "required": ["query"],
    }

    def init(self) -> None:  # required by Tool protocol; nothing to do
        return None

    async def execute(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        axis: str | None = None,
        **_: Any,
    ) -> str:
        # Async tool: offload the (blocking) retriever call to a worker
        # thread so the parent asyncio loop stays free to drive other
        # judges' LLM calls in parallel.
        if not query or not query.strip():
            return "Error: empty query. Pass a focused natural-language question."

        merged_filters: dict[str, Any] = dict(filters or {})
        if axis:
            merged_filters["axis"] = axis
        single = bool(merged_filters.get("axis") or merged_filters.get("decision_axis"))
        if top_k is None:
            top_k = 3 if single else 8
        top_k = max(1, min(int(top_k), 12))
        retriever = get_retriever()

        try:
            chunks = await asyncio.to_thread(
                retriever.retrieve,
                query=query.strip(),
                top_k=top_k,
                filters=merged_filters or None,
            )
        except Exception as e:  # never crash an agent over a tool error
            return f"Error querying GraphRAG backend ({type(e).__name__}): {e}"

        # CIExplainer post-gate: drop correlational IAC-pushing snippets
        # when the case-scoped attribution flags soft-sign over-call risk
        # (or when filters alone imply pure_ground_glass).
        gated_note = ""
        from lung_agents.graphrag.config import get_case_causal
        from lung_agents.causal_explainer import (
            attribution_from_filters,
            gate_evidence_chunks,
        )

        causal = get_case_causal()
        if causal is None:
            causal = attribution_from_filters(merged_filters)
        n_before = len(chunks)
        if causal is not None and chunks:
            chunks = gate_evidence_chunks(chunks, causal)
            n_dropped = n_before - len(chunks)
            if n_dropped:
                gated_note = (
                    f" [causal-gate dropped {n_dropped}/{n_before} "
                    f"correlational chunk(s); "
                    f"soft_sign_overcall_risk="
                    f"{causal.soft_sign_overcall_risk}]"
                )

        if not chunks:
            if not is_configured() and not gated_note:
                return (
                    "GraphRAG knowledge base is not yet configured (NullRetriever "
                    "is active). No external evidence available — rely on the "
                    "report and image and proceed to give your JUDGEMENT."
                )
            if gated_note:
                return (
                    f"No knowledge-base hits after causal gating for query: "
                    f"{query!r}.{gated_note} Rely on STRUCTURED_FACTS density "
                    f"hierarchy; do not upgrade pure_ground_glass to IAC on "
                    f"soft signs alone."
                )
            return f"No knowledge-base hits for query: {query!r}"

        # Group display by decision axis when metadata is present.
        by_axis: dict[str, list] = {}
        unscoped: list = []
        for chunk in chunks:
            ax = (chunk.metadata or {}).get("axis")
            if ax:
                by_axis.setdefault(str(ax), []).append(chunk)
            else:
                unscoped.append(chunk)

        mode = (
            f"single-axis={merged_filters.get('axis')}"
            if single
            else "per-axis (all decision axes)"
        )
        lines = [
            f"GraphRAG returned {len(chunks)} chunks [{mode}] "
            f"for query: {query!r}{gated_note}",
            "",
        ]
        n = 0
        for ax in list(AXES) + [a for a in by_axis if a not in AXES]:
            group = by_axis.get(ax) or []
            if not group:
                continue
            lines.append(f"----- axis: {ax} ({len(group)} hit(s)) -----")
            for chunk in group:
                n += 1
                lines.append(f"=== Result {n} ===")
                lines.append(chunk.to_display())
                aq = (chunk.metadata or {}).get("axis_query")
                if aq:
                    lines.append(f"(axis_query) {aq}")
                lines.append("")
        if unscoped:
            lines.append(f"----- unscoped ({len(unscoped)} hit(s)) -----")
            for chunk in unscoped:
                n += 1
                lines.append(f"=== Result {n} ===")
                lines.append(chunk.to_display())
                lines.append("")
        return "\n".join(lines).rstrip()
