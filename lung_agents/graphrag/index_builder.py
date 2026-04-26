"""Stub for converting a raw corpus into a queryable GraphRAG index.

The user will provide the raw corpus later. To make plugging it in
painless, this module fixes the **input contract** now and leaves the
heavy lifting (entity extraction, graph construction, community
summarization) for a follow-up implementation.

Expected corpus formats
-----------------------
Either of the following layouts under a single root directory:

1. **Flat text/markdown layout** — one document per file::

       corpus_root/
         fleischner_glossary.md
         iaslc_grading_2020.txt
         shenzhen_lung_cases_dx.md

   Documents will be chunked by paragraph (configurable).

2. **JSONL layout** — one chunk per line, ready to embed::

       corpus_root/chunks.jsonl
       # each line:
       {
         "chunk_id": "iaslc_2020::p7",
         "text": "Adenocarcinoma in situ (AIS) is defined as ...",
         "source": "IASLC Grading System 2020, p.7",
         "entities": ["AIS", "lepidic", "adenocarcinoma"],
         "metadata": {"section": "definitions"}
       }

The :func:`build_index` function below is intentionally a stub: it
inspects the corpus root, decides which loader to use, and writes a
canonical ``chunks.jsonl`` (plus, eventually, a graph file) under
``output_dir``. The placeholder implementation just round-trips the
JSONL layout so the rest of the pipeline can be exercised end-to-end.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterator

from lung_agents.graphrag.preprocess import preprocess_file, preprocess_text
from lung_agents.graphrag.retriever import (
    InMemoryEmbeddingRetriever,
    RetrievedChunk,
)


CANONICAL_CHUNKS_NAME = "chunks.jsonl"
CANONICAL_GRAPH_NAME = "graph.json"  # reserved for future use


def detect_layout(corpus_path: str | Path) -> str:
    """Return ``'jsonl'``, ``'flat_text'``, ``'single_file'``, or raise."""
    p = Path(corpus_path)
    if not p.exists():
        raise FileNotFoundError(f"corpus path not found: {p}")
    if p.is_file():
        if p.suffix.lower() in (".txt", ".md"):
            return "single_file"
        if p.suffix.lower() in (".jsonl",):
            return "jsonl"
        raise ValueError(f"unsupported single-file corpus type: {p.suffix}")
    if (p / CANONICAL_CHUNKS_NAME).exists():
        return "jsonl"
    text_files = list(p.glob("*.md")) + list(p.glob("*.txt"))
    if text_files:
        return "flat_text"
    raise ValueError(
        f"could not auto-detect corpus layout under {p}. Expected a single "
        f".txt/.md file, a directory containing {CANONICAL_CHUNKS_NAME}, or "
        f"a directory of *.md/*.txt files."
    )


# ── Loaders ───────────────────────────────────────────────────────────

def _iter_jsonl_chunks(path: Path) -> Iterator[RetrievedChunk]:
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            yield RetrievedChunk(
                chunk_id=str(rec.get("chunk_id") or rec.get("id") or f"chunk_{i}"),
                text=str(rec.get("text", "")),
                source=str(rec.get("source", "")),
                entities=list(rec.get("entities") or []),
                metadata=dict(rec.get("metadata") or {}),
            )


def _iter_flat_text_chunks(
    root: Path,
    min_chars: int = 80,
) -> Iterator[RetrievedChunk]:
    """Markdown/text directory loader — runs the Chinese preprocessor per file."""
    for path in sorted(root.glob("*")):
        if path.suffix.lower() not in (".md", ".txt"):
            continue
        for chunk in preprocess_file(path):
            if len(chunk.text) >= min_chars:
                yield chunk


def load_corpus(corpus_path: str | Path) -> list[RetrievedChunk]:
    """Read every chunk under the corpus path into memory.

    Accepts a directory (jsonl / flat_text layouts) or a single .txt/.md
    file (passed through the Chinese preprocessor).
    """
    p = Path(corpus_path)
    layout = detect_layout(p)
    if layout == "jsonl":
        return list(_iter_jsonl_chunks(p / CANONICAL_CHUNKS_NAME if p.is_dir() else p))
    if layout == "single_file":
        return preprocess_file(p)
    return list(_iter_flat_text_chunks(p))


# ── Index building (stub) ─────────────────────────────────────────────

def build_index(
    corpus_path: str | Path,
    output_dir: str | Path,
    *,
    embedding_model: str = "text-embedding-3-small",
    overwrite: bool = False,
) -> Path:
    """Persist a canonical chunks.jsonl from any supported corpus layout.

    What this currently does:
      * detect the corpus layout (single .txt/.md file, flat directory,
        or canonical jsonl)
      * for raw text it runs :mod:`lung_agents.graphrag.preprocess` —
        LaTeX normalization + hierarchical CJK section splitting +
        radiology entity extraction
      * write the canonical ``chunks.jsonl`` under ``output_dir``

    What is left as a follow-up (when a real graph is needed):
      * compute and persist embeddings into ``embeddings.npy``
      * extract relations between entities via an LLM and write
        ``graph.json`` / community summaries
      * call out to ``graphrag`` / ``nano-graphrag`` / ``llamaindex``

    Returns the path to the written ``chunks.jsonl``.
    """
    p = Path(corpus_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    target = out / CANONICAL_CHUNKS_NAME

    if target.exists() and not overwrite:
        raise FileExistsError(
            f"{target} already exists; pass overwrite=True to rebuild."
        )

    chunks = load_corpus(p)
    with target.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")
    return target


def load_retriever_from_index(
    index_dir: str | Path,
    embedding_model: str = "text-embedding-3-small",
) -> InMemoryEmbeddingRetriever:
    """Load the canonical chunks.jsonl as an in-memory retriever.

    Use this as a quick way to wire your corpus into the agents while
    you decide on the final GraphRAG backend.
    """
    chunks_path = Path(index_dir) / CANONICAL_CHUNKS_NAME
    if not chunks_path.exists():
        raise FileNotFoundError(f"no chunks index at {chunks_path}")
    return InMemoryEmbeddingRetriever.from_jsonl(
        chunks_path, embedding_model=embedding_model
    )
