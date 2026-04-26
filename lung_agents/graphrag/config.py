"""Module-level singleton holding the active GraphRAG retriever.

Why a singleton instead of dependency injection? EasyAgent's tools are
discovered and instantiated once by ``ToolManager`` and then handed back
to every agent. The tool object itself can't take per-call constructor
arguments, so it needs a way to look up the live retriever at execute
time. A simple module-level slot, mutated through
:func:`configure_retriever`, is the cleanest pattern for this.
"""
from __future__ import annotations

import threading
from typing import Any

from lung_agents.graphrag.retriever import NullRetriever, Retriever

_lock = threading.Lock()
_active: Retriever = NullRetriever()


def configure_retriever(retriever: Retriever) -> None:
    """Install ``retriever`` as the global GraphRAG backend.

    Call this once at process start (after building / loading your
    knowledge base) and every :class:`GraphRAGSearchTool` invocation
    from any judge agent will hit it.
    """
    global _active
    if not isinstance(retriever, Retriever):
        raise TypeError(
            f"{retriever!r} does not implement the Retriever protocol "
            "(needs `name` attr and `retrieve(query, top_k, filters)`)"
        )
    with _lock:
        _active = retriever


def get_retriever() -> Retriever:
    """Return the currently installed retriever (always non-None)."""
    return _active


def reset_retriever() -> None:
    """Reset the slot back to :class:`NullRetriever` — used in tests."""
    global _active
    with _lock:
        _active = NullRetriever()


def is_configured() -> bool:
    """``True`` once a non-null retriever has been installed."""
    return not isinstance(_active, NullRetriever)


def info() -> dict[str, Any]:
    """Diagnostic dict for logging / health checks."""
    return {
        "name": getattr(_active, "name", type(_active).__name__),
        "configured": is_configured(),
        "type": type(_active).__name__,
    }
