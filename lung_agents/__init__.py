"""Multi-agent lung nodule malignancy classification framework.

Built on top of the EasyAgent framework. Each judge agent reasons over the
CT report and the corresponding image using a ReAct-style prompt; agents
debate for multiple rounds coordinated by a SummaryAgent until at least
half of them converge on the same class.
"""

# Make the vendored EasyAgent importable without `pip install -e`. This must
# happen before any submodule import that touches `easyagent`.
import sys as _sys
from pathlib import Path as _Path

_EASYAGENT = _Path(__file__).resolve().parent.parent / "EasyAgent"
if _EASYAGENT.exists() and str(_EASYAGENT) not in _sys.path:
    _sys.path.insert(0, str(_EASYAGENT))

from lung_agents.causal_explainer import (
    CausalAttribution,
    CausalEffect,
    attribute_scaffold,
    attribution_from_filters,
    compute_causal_effects,
    gate_evidence_chunks,
    outcome_score,
)
from lung_agents.conversation import (
    AgentResponse,
    ConversationStore,
    RoundRecord,
)
from lung_agents.dataset import LungCase, LungDataset
from lung_agents.g2texplainer import render_causal_narrative
from lung_agents.graphrag import (
    GRAPHRAG_TOOL_NAME,
    InMemoryEmbeddingRetriever,
    NullRetriever,
    RetrievedChunk,
    Retriever,
    configure_retriever,
    get_retriever,
    reset_retriever,
)
from lung_agents.judge_agent import JudgeAgent
from lung_agents.labels import (
    ALL_LABELS,
    LABEL_TO_CN,
    CN_TO_LABEL,
    normalize_label,
)
from lung_agents.orchestrator import DebateOrchestrator, DebateResult
from lung_agents.scaffold import StructuredNoduleScaffold, build_scaffold
from lung_agents.summary_agent import SummaryAgent

__all__ = [
    "AgentResponse",
    "ConversationStore",
    "RoundRecord",
    "LungCase",
    "LungDataset",
    "JudgeAgent",
    "SummaryAgent",
    "DebateOrchestrator",
    "DebateResult",
    "StructuredNoduleScaffold",
    "build_scaffold",
    "ALL_LABELS",
    "LABEL_TO_CN",
    "CN_TO_LABEL",
    "normalize_label",
    # Causal explanation layer (CIExplainer + G2TeXPlainer analogue)
    "CausalAttribution",
    "CausalEffect",
    "attribute_scaffold",
    "attribution_from_filters",
    "compute_causal_effects",
    "outcome_score",
    "gate_evidence_chunks",
    "render_causal_narrative",
    # GraphRAG layer
    "Retriever",
    "RetrievedChunk",
    "NullRetriever",
    "InMemoryEmbeddingRetriever",
    "configure_retriever",
    "get_retriever",
    "reset_retriever",
    "GRAPHRAG_TOOL_NAME",
]
