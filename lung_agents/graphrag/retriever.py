"""Retriever protocol + reference backends for the GraphRAG layer.

The judge agents see the GraphRAG knowledge base only through one entry
point — :class:`Retriever.retrieve`. By keeping the protocol narrow we can
ship multiple backends (true GraphRAG, plain embedding KNN, BM25, …)
without touching the agents or the tool wrapper.

A :class:`RetrievedChunk` is the smallest unit returned. The fields are
deliberately minimal so different backends (chunk-based, entity-based,
community-based) can map onto it.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence, runtime_checkable


@dataclass
class RetrievedChunk:
    """A single piece of evidence returned to the agent.

    Attributes
    ----------
    chunk_id   : stable identifier (e.g. "doc7::p3" or entity name)
    text       : the actual text the agent will read
    score      : relevance score in ``[0, 1]`` if available
    source     : human-readable source string (file name, URL, etc.)
    entities   : optional list of related entity names from the graph
    metadata   : free-form structured fields (lobe, density, etc.)
    """

    chunk_id: str
    text: str
    score: float = 0.0
    source: str = ""
    entities: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_display(self, max_chars: int = 600) -> str:
        text = self.text.strip()
        if len(text) > max_chars:
            text = text[: max_chars - 3] + "..."
        head_bits = [f"id={self.chunk_id}"]
        if self.source:
            head_bits.append(f"source={self.source}")
        axis = (self.metadata or {}).get("axis")
        if axis:
            head_bits.append(f"axis={axis}")
        if self.score:
            head_bits.append(f"score={self.score:.3f}")
        if self.entities:
            head_bits.append(f"entities={','.join(self.entities[:6])}")
        head = " | ".join(head_bits)
        return f"[{head}]\n{text}"


@runtime_checkable
class Retriever(Protocol):
    """Minimal interface every retriever backend must satisfy."""

    name: str

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Return up to ``top_k`` chunks relevant to ``query``.

        ``filters`` is an optional metadata filter (e.g. ``{"density":
        "ground-glass"}``). Backends are free to ignore it.
        """
        ...


# ── NullRetriever ─────────────────────────────────────────────────────

class NullRetriever:
    """A safe placeholder used until the user wires up a real backend.

    It returns an empty list and a one-liner explaining the situation,
    so the agent loop never crashes if the tool is invoked before a
    corpus has been indexed.
    """

    name = "null"

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        return []


# ── InMemoryEmbeddingRetriever ────────────────────────────────────────

class InMemoryEmbeddingRetriever:
    """Tiny baseline retriever — embedding KNN over an in-memory list.

    Useful for two things:
      1. Smoke-testing the whole tool wiring before you finish building
         your full GraphRAG index.
      2. Plugging in a precomputed embedding dump (`load_jsonl`) when
         your true GraphRAG backend is overkill for an experiment.

    The expected JSONL format is one record per line::

        {
          "chunk_id": "lung_textbook::p42",
          "text": "Pure ground-glass nodules typically correspond to AIS ...",
          "embedding": [0.012, -0.034, ...],     # optional, will be (re)computed if missing
          "source": "Fleischner Society Glossary",
          "entities": ["AIS", "ground-glass", "Fleischner"],
          "metadata": {"lobe": "any", "density": "ground-glass"}
        }

    Embedding model defaults to LiteLLM's ``text-embedding-3-small`` but
    can be overridden via the constructor.
    """

    name = "in_memory_embedding"

    def __init__(
        self,
        chunks: Iterable[RetrievedChunk] | None = None,
        embedding_model: str = "text-embedding-3-small",
    ):
        self._embedding_model = embedding_model
        self._chunks: list[RetrievedChunk] = list(chunks or [])
        self._embeddings: list[list[float]] = []

    # ── Loaders ───────────────────────────────────────────────────────

    @classmethod
    def from_jsonl(
        cls,
        path: str | Path,
        embedding_model: str = "text-embedding-3-small",
    ) -> "InMemoryEmbeddingRetriever":
        chunks: list[RetrievedChunk] = []
        with Path(path).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                chunks.append(
                    RetrievedChunk(
                        chunk_id=str(rec.get("chunk_id") or rec.get("id") or len(chunks)),
                        text=str(rec.get("text", "")),
                        source=str(rec.get("source", "")),
                        entities=list(rec.get("entities") or []),
                        metadata=dict(rec.get("metadata") or {}),
                    )
                )
        retriever = cls(chunks=chunks, embedding_model=embedding_model)
        # Try to read precomputed embeddings if present
        with Path(path).open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if "embedding" in rec:
                    if len(retriever._embeddings) <= i:
                        retriever._embeddings.extend(
                            [] for _ in range(i - len(retriever._embeddings) + 1)
                        )
                    retriever._embeddings[i] = list(rec["embedding"])
        return retriever

    # ── Indexing ──────────────────────────────────────────────────────

    def build(self) -> None:
        """Compute embeddings for any chunks that don't already have one."""
        if len(self._embeddings) == len(self._chunks) and all(
            self._embeddings
        ):
            return
        import litellm

        texts = [c.text for c in self._chunks]
        resp = litellm.embedding(model=self._embedding_model, input=texts)
        self._embeddings = [d["embedding"] for d in resp["data"]]

    # ── Query ─────────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        if not self._chunks:
            return []
        if len(self._embeddings) != len(self._chunks):
            self.build()

        import litellm

        q_resp = litellm.embedding(model=self._embedding_model, input=[query])
        q_vec = q_resp["data"][0]["embedding"]

        scored: list[tuple[float, int]] = []
        for i, vec in enumerate(self._embeddings):
            chunk = self._chunks[i]
            if filters and not _match_filters(chunk.metadata, filters):
                continue
            scored.append((_cosine(q_vec, vec), i))
        scored.sort(reverse=True)

        results: list[RetrievedChunk] = []
        for score, i in scored[:top_k]:
            base = self._chunks[i]
            results.append(
                RetrievedChunk(
                    chunk_id=base.chunk_id,
                    text=base.text,
                    score=score,
                    source=base.source,
                    entities=list(base.entities),
                    metadata=dict(base.metadata),
                )
            )
        return results


# ── Helpers ───────────────────────────────────────────────────────────

def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _match_filters(metadata: dict[str, Any], filters: dict[str, Any]) -> bool:
    for k, v in filters.items():
        if metadata.get(k) != v:
            return False
    return True
