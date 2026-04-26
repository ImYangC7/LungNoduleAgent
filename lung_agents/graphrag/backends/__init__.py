"""Concrete retriever backends.

Each backend implements :class:`lung_agents.graphrag.retriever.Retriever` and
can be installed via :func:`lung_agents.graphrag.config.configure_retriever`.

The :class:`MicrosoftGraphRAGRetriever` here wraps the official
``graphrag`` package (https://github.com/microsoft/graphrag) and is the
recommended production backend.
"""
from lung_agents.graphrag.backends.msgraphrag import (
    MicrosoftGraphRAGRetriever,
    load_msgraphrag_retriever,
)

__all__ = [
    "MicrosoftGraphRAGRetriever",
    "load_msgraphrag_retriever",
]
