"""GraphRAG search tool — exposed to judge agents via EasyAgent's ToolManager.

The tool itself is stateless; it forwards every call to whichever
:class:`~lung_agents.graphrag.retriever.Retriever` is currently held by
:mod:`lung_agents.graphrag.config`. That indirection lets the user swap
backends (null → embedding → real graph) at runtime without rebuilding
any agent.

Conventions
-----------
* The tool returns a single string formatted as numbered chunks. Empty
  results return a clear "no hits" message rather than an exception, so
  the agent can react gracefully.
* If no retriever has been configured yet, the tool says so explicitly
  — the judge agent's prompt is instructed to fall back on its own
  reasoning in that case.
"""
from __future__ import annotations

import asyncio
from typing import Any

from agentbase.tool.manager import register_tool

from lung_agents.graphrag.config import get_retriever, is_configured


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
        "Search the curated lung-nodule knowledge base (radiology guidelines, "
        "histology criteria, prior annotated cases) for snippets relevant to "
        "the current case. Use this BEFORE giving your JUDGEMENT to ground "
        "your reasoning in evidence. Issue focused queries about specific "
        "imaging features (e.g. 'pure ground-glass nodule lepidic AIS criteria') "
        "rather than copy-pasting the whole report."
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "A focused natural-language query. Examples: "
                    "'criteria for minimally invasive adenocarcinoma part-solid <5mm solid'; "
                    "'spiculated margin pleural retraction invasive adenocarcinoma'."
                ),
            },
            "top_k": {
                "type": "integer",
                "description": "Maximum number of chunks to return (1-10). Default 5.",
            },
            "filters": {
                "type": "object",
                "description": (
                    "Optional metadata filter dict, e.g. {\"density\": "
                    "\"ground-glass\"} or {\"section\": \"definitions\"}. "
                    "Backend may ignore unknown keys."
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
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        **_: Any,
    ) -> str:
        # Async tool: offload the (blocking) retriever call to a worker
        # thread so the parent asyncio loop stays free to drive other
        # judges' LLM calls in parallel. Without this, an msft graphrag
        # search inside one judge would freeze every other judge in the
        # same case (and every other case in the same process).
        if not query or not query.strip():
            return "Error: empty query. Pass a focused natural-language question."

        top_k = max(1, min(int(top_k or 5), 10))
        retriever = get_retriever()

        try:
            chunks = await asyncio.to_thread(
                retriever.retrieve,
                query=query.strip(),
                top_k=top_k,
                filters=filters,
            )
        except Exception as e:  # never crash an agent over a tool error
            return f"Error querying GraphRAG backend ({type(e).__name__}): {e}"

        if not chunks:
            if not is_configured():
                return (
                    "GraphRAG knowledge base is not yet configured (NullRetriever "
                    "is active). No external evidence available — rely on the "
                    "report and image and proceed to give your JUDGEMENT."
                )
            return f"No knowledge-base hits for query: {query!r}"

        lines = [
            f"GraphRAG returned {len(chunks)} chunks for query: {query!r}",
            "",
        ]
        for i, chunk in enumerate(chunks, 1):
            lines.append(f"=== Result {i} ===")
            lines.append(chunk.to_display())
            lines.append("")
        return "\n".join(lines).rstrip()
