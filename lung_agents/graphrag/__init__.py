"""GraphRAG knowledge-base layer for the lung multi-agent system.

Layout
------
* :mod:`lung_agents.graphrag.retriever` — abstract :class:`Retriever`
  protocol, the :class:`RetrievedChunk` payload, and ready-made
  :class:`NullRetriever` / :class:`InMemoryEmbeddingRetriever` backends.
* :mod:`lung_agents.graphrag.index_builder` — stubs for converting a raw
  corpus into a queryable graph index. The user will supply the corpus
  later; the format is documented in this module's docstring.
* :mod:`lung_agents.graphrag.config` — module-level singleton holding the
  active retriever, plus :func:`configure_retriever` to swap it.
* :mod:`lung_agents.graphrag.tool` — :class:`GraphRAGSearchTool`, a
  Tool-protocol class auto-registered with EasyAgent's :class:`ToolManager`.
"""
from lung_agents.graphrag.config import (
    configure_retriever,
    get_case_causal,
    get_retriever,
    reset_case_causal,
    reset_retriever,
    set_case_causal,
)
from lung_agents.graphrag.retriever import (
    InMemoryEmbeddingRetriever,
    NullRetriever,
    RetrievedChunk,
    Retriever,
)
from lung_agents.graphrag.decision_axis_kb import (
    AXES,
    CompositeRetriever,
    DecisionAxisRetriever,
    build_all_axis_queries,
    build_axis_query,
)
# Importing the tool module triggers @register_tool, making the tool
# available to ToolManager even before any judge agent is built.
from lung_agents.graphrag import tool as _tool_module  # noqa: F401

GRAPHRAG_TOOL_NAME = "graphrag_search"


def _load_msgraphrag(*args, **kwargs):
    """Lazy loader for the optional Microsoft GraphRAG adapter.

    Importing :mod:`lung_agents.graphrag.backends.msgraphrag` pulls in the
    heavy ``graphrag`` package; we defer that import until the user
    explicitly asks for it.
    """
    from lung_agents.graphrag.backends.msgraphrag import (
        load_msgraphrag_retriever,
    )
    return load_msgraphrag_retriever(*args, **kwargs)


__all__ = [
    "configure_retriever",
    "get_retriever",
    "reset_retriever",
    "set_case_causal",
    "get_case_causal",
    "reset_case_causal",
    "Retriever",
    "RetrievedChunk",
    "NullRetriever",
    "InMemoryEmbeddingRetriever",
    "DecisionAxisRetriever",
    "CompositeRetriever",
    "AXES",
    "build_axis_query",
    "build_all_axis_queries",
    "GRAPHRAG_TOOL_NAME",
    "_load_msgraphrag",
]
