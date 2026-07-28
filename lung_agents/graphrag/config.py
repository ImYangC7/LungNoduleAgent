"""Module-level singleton holding the active GraphRAG retriever.

Why a singleton instead of dependency injection? EasyAgent's tools are
discovered and instantiated once by ``ToolManager`` and then handed back
to every agent. The tool object itself can't take per-call constructor
arguments, so it needs a way to look up the live retriever at execute
time. A simple module-level slot, mutated through
:func:`configure_retriever`, is the cleanest pattern for this.

Case-scoped causal context uses :class:`contextvars.ContextVar` so that
``--concurrency N`` parallel cases do not overwrite each other's
CIExplainer gates.
"""
from __future__ import annotations

import contextvars
import threading
from typing import TYPE_CHECKING, Any

from lung_agents.graphrag.retriever import NullRetriever, Retriever

if TYPE_CHECKING:
    from lung_agents.causal_explainer import CausalAttribution

_lock = threading.Lock()
_active: Retriever = NullRetriever()

# Per-asyncio-task causal attribution for GraphRAG post-retrieval gating.
_case_causal: contextvars.ContextVar[CausalAttribution | None] = contextvars.ContextVar(
    "lung_agents_case_causal", default=None
)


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


def set_case_causal(attribution: "CausalAttribution | None") -> contextvars.Token:
    """Bind CIExplainer attribution for the current asyncio task/case."""
    return _case_causal.set(attribution)


def get_case_causal() -> "CausalAttribution | None":
    """Return the case-scoped attribution, or ``None`` if unset."""
    return _case_causal.get()


def reset_case_causal(token: contextvars.Token | None = None) -> None:
    """Clear or restore the case-scoped attribution."""
    if token is not None:
        _case_causal.reset(token)
    else:
        _case_causal.set(None)


def info() -> dict[str, Any]:
    """Diagnostic dict for logging / health checks."""
    causal = get_case_causal()
    return {
        "name": getattr(_active, "name", type(_active).__name__),
        "configured": is_configured(),
        "type": type(_active).__name__,
        "case_causal": (
            None
            if causal is None
            else {
                "case_id": causal.case_id,
                "baseline": causal.baseline_label,
                "soft_sign_overcall_risk": causal.soft_sign_overcall_risk,
            }
        ),
    }
