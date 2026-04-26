"""Adapter wrapping Microsoft GraphRAG behind the local Retriever protocol.

The adapter:

1. Loads a graphrag workspace's :class:`GraphRagConfig` via
   :func:`graphrag.config.load_config.load_config`.
2. Reads the indexed parquet artifacts (entities, relationships,
   text_units, communities, community_reports, optional covariates) into
   in-memory pandas DataFrames once at startup.
3. Routes :meth:`retrieve` calls into either ``api.local_search`` or
   ``api.global_search`` (configurable per call via the ``filters``
   argument), then synthesizes one :class:`RetrievedChunk` per supporting
   text unit / community report so the calling agent sees the same shape
   it would from the embedding baseline.

Notes
-----
* Microsoft GraphRAG returns a single LLM-synthesized **answer** plus a
  ``context_data`` payload of supporting tables (entities, relationships,
  reports, sources). For our agent we want both: the answer becomes the
  first chunk (high priority), and each cited source / community report
  becomes a follow-up chunk so the agent can drill in.
* ``api.local_search`` and ``api.global_search`` are async; the
  ``Retriever.retrieve`` protocol is sync, so we drive the coroutine via
  ``asyncio.run`` (with a small fallback if we are already inside an event
  loop, which is the case when called from a JudgeAgent).
"""
from __future__ import annotations

import asyncio
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

from lung_agents.graphrag.retriever import RetrievedChunk

logger = logging.getLogger(__name__)


# ── Lazy imports — graphrag is heavy and optional ─────────────────────

def _import_graphrag():
    """Import graphrag lazily so the rest of lung_agents stays importable
    even when the user has not installed the official package."""
    try:
        from graphrag import api as gr_api  # noqa: WPS433
        from graphrag.config.load_config import load_config  # noqa: WPS433
        from graphrag.cli.query import _resolve_output_files  # noqa: WPS433
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Microsoft GraphRAG is not installed. Run `pip install graphrag` "
            "(>=3.0.0) and re-run."
        ) from exc
    return gr_api, load_config, _resolve_output_files


# ── Async-from-sync helper ────────────────────────────────────────────

def _run_coro_blocking(coro):
    """Run an async coroutine from a synchronous context, even when an
    event loop is already running in the calling thread.

    JudgeAgent's tool dispatch eventually calls this from inside the
    asyncio loop running the debate, so a plain ``asyncio.run`` would
    raise ``RuntimeError: asyncio.run() cannot be called from a running
    event loop``. We hand the coroutine off to a worker thread that
    starts its own loop.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    # We are inside a running loop — offload to a fresh loop in a thread
    box: dict[str, Any] = {}

    def _runner() -> None:
        try:
            box["result"] = asyncio.run(coro)
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box["result"]


# ── The adapter ───────────────────────────────────────────────────────

class MicrosoftGraphRAGRetriever:
    """Retriever backed by an indexed Microsoft GraphRAG workspace.

    Parameters
    ----------
    workspace_root :
        Path to the directory that contains ``settings.yaml``, ``input/``,
        ``output/``, and ``prompts/``. The same path you would pass to
        ``graphrag query --root``.
    default_search :
        ``"local"`` (default) or ``"global"``. ``local`` is entity-grounded
        and best for "what does X mean / which features predict Y" style
        questions. ``global`` is community-summary-grounded and best for
        broad survey questions. Per-call override via the ``filters`` arg.
    community_level :
        Hierarchical community depth to retrieve from. Higher = finer.
        For our small lung corpus 2 is a sensible default.
    response_type :
        Free-form description of the response shape passed to the LLM,
        used inside graphrag's prompts. ``"multiple paragraphs"`` is the
        default; for terse retrieval we use ``"a concise list of bullet
        points with citations"``.
    """

    name = "ms_graphrag"

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        default_search: str = "local",
        community_level: int = 2,
        response_type: str = "a concise list of bullet points with citations",
    ):
        if default_search not in ("local", "global"):
            raise ValueError(
                f"default_search must be 'local' or 'global', got {default_search!r}"
            )
        self._root = Path(workspace_root).resolve()
        if not self._root.exists():
            raise FileNotFoundError(f"workspace not found: {self._root}")
        if not (self._root / "settings.yaml").exists():
            raise FileNotFoundError(
                f"missing settings.yaml under {self._root}"
            )

        self._default_search = default_search
        self._community_level = community_level
        self._response_type = response_type

        self._gr_api, load_config, resolve_output = _import_graphrag()
        logger.info("Loading GraphRAG config from %s", self._root)
        self._config = load_config(root_dir=self._root, cli_overrides={})

        # Pre-load every parquet table once. The corpus is small enough that
        # this is fast and saves repeated disk hits per query.
        logger.info("Loading GraphRAG output tables…")
        df_dict = resolve_output(
            config=self._config,
            output_list=[
                "entities",
                "communities",
                "community_reports",
                "text_units",
                "relationships",
            ],
            optional_list=["covariates"],
        )
        self._entities: pd.DataFrame = df_dict["entities"]
        self._communities: pd.DataFrame = df_dict["communities"]
        self._community_reports: pd.DataFrame = df_dict["community_reports"]
        self._text_units: pd.DataFrame = df_dict["text_units"]
        self._relationships: pd.DataFrame = df_dict["relationships"]
        self._covariates: pd.DataFrame | None = df_dict.get("covariates")
        logger.info(
            "Loaded GraphRAG: %d entities, %d relationships, %d text_units, "
            "%d communities, %d community_reports",
            len(self._entities),
            len(self._relationships),
            len(self._text_units),
            len(self._communities),
            len(self._community_reports),
        )

    # ── Retriever protocol entry point ──────────────────────────────────

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Run a GraphRAG search and return chunks for the agent.

        ``filters`` may set ``"search": "local"|"global"`` to override the
        default search mode for this call, and ``"community_level": int``
        to override the depth.
        """
        filters = filters or {}
        search = filters.get("search") or self._default_search
        community_level = int(
            filters.get("community_level") or self._community_level
        )

        try:
            answer, context = self._do_search(
                query=query,
                search=search,
                community_level=community_level,
            )
        except Exception as exc:  # never crash the calling agent
            logger.warning("GraphRAG search failed: %s", exc)
            return [
                RetrievedChunk(
                    chunk_id="error",
                    text=f"GraphRAG {search} search failed: {exc}",
                    score=0.0,
                    source="ms_graphrag",
                    metadata={"error": True, "search": search},
                )
            ]

        return self._format_results(
            query=query,
            search=search,
            answer=answer,
            context=context,
            top_k=top_k,
        )

    # ── Internals ──────────────────────────────────────────────────────

    def _do_search(
        self,
        *,
        query: str,
        search: str,
        community_level: int,
    ) -> tuple[Any, Any]:
        gr_api = self._gr_api
        if search == "local":
            coro = gr_api.local_search(
                config=self._config,
                entities=self._entities,
                communities=self._communities,
                community_reports=self._community_reports,
                text_units=self._text_units,
                relationships=self._relationships,
                covariates=self._covariates,
                community_level=community_level,
                response_type=self._response_type,
                query=query,
                verbose=False,
            )
        else:  # global
            coro = gr_api.global_search(
                config=self._config,
                entities=self._entities,
                communities=self._communities,
                community_reports=self._community_reports,
                community_level=community_level,
                dynamic_community_selection=False,
                response_type=self._response_type,
                query=query,
                verbose=False,
            )
        return _run_coro_blocking(coro)

    def _format_results(
        self,
        *,
        query: str,
        search: str,
        answer: Any,
        context: Any,
        top_k: int,
    ) -> list[RetrievedChunk]:
        chunks: list[RetrievedChunk] = []

        # 1) The synthesized answer is always the first chunk
        answer_text = _stringify_answer(answer)
        if answer_text:
            chunks.append(
                RetrievedChunk(
                    chunk_id=f"{search}::answer",
                    text=answer_text,
                    score=1.0,
                    source="ms_graphrag",
                    metadata={"kind": "answer", "search": search},
                )
            )

        # 2) Walk supporting context tables and surface them as chunks.
        #    context is typically a dict of name -> DataFrame.
        if isinstance(context, dict):
            # Order matters: prefer the most informative tables first
            for table_key in (
                "reports",
                "community_reports",
                "sources",
                "text_units",
                "entities",
                "relationships",
            ):
                if table_key not in context:
                    continue
                table = context[table_key]
                if isinstance(table, pd.DataFrame):
                    chunks.extend(
                        _df_to_chunks(table, kind=table_key, search=search)
                    )

        # Cap to top_k after synthesis
        return chunks[: max(top_k, 1)]


# ── Loader convenience ───────────────────────────────────────────────

def load_msgraphrag_retriever(
    workspace_root: str | Path,
    **kwargs: Any,
) -> MicrosoftGraphRAGRetriever:
    """One-line helper used by ``main.py`` and notebooks."""
    return MicrosoftGraphRAGRetriever(workspace_root, **kwargs)


# ── Helpers ──────────────────────────────────────────────────────────

def _stringify_answer(answer: Any) -> str:
    if answer is None:
        return ""
    if isinstance(answer, str):
        return answer.strip()
    if isinstance(answer, dict):
        # graphrag occasionally returns a dict with 'response' / 'answer'
        for key in ("response", "answer", "content", "text"):
            if key in answer and answer[key]:
                return str(answer[key]).strip()
    if isinstance(answer, list):
        return "\n".join(str(x) for x in answer if x)
    return str(answer)


def _df_to_chunks(
    df: pd.DataFrame,
    *,
    kind: str,
    search: str,
    max_rows: int = 6,
    max_chars: int = 700,
) -> list[RetrievedChunk]:
    """Render a small slice of a context DataFrame into RetrievedChunks."""
    if df is None or df.empty:
        return []
    rows = df.head(max_rows).to_dict(orient="records")
    out: list[RetrievedChunk] = []
    for i, row in enumerate(rows):
        text = _row_text(row)
        if not text:
            continue
        out.append(
            RetrievedChunk(
                chunk_id=f"{search}::{kind}::{i}",
                text=text[:max_chars],
                score=0.5,
                source=str(row.get("title") or row.get("id") or kind),
                entities=_row_entities(row),
                metadata={"kind": kind, "search": search},
            )
        )
    return out


def _row_text(row: dict) -> str:
    """Pick the most informative text field from a graphrag context row."""
    for key in (
        "content",
        "summary",
        "description",
        "text",
        "title",
        "name",
    ):
        v = row.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
    # Fallback: dump key=val pairs of any string fields
    bits = [
        f"{k}={v}"
        for k, v in row.items()
        if isinstance(v, str) and v and len(v) < 200
    ]
    return " | ".join(bits[:6])


def _row_entities(row: dict) -> list[str]:
    """Pull a small entity-name list out of a context row if present."""
    for key in ("entity", "entities", "name"):
        v = row.get(key)
        if isinstance(v, str):
            return [v]
        if isinstance(v, (list, tuple)):
            return [str(x) for x in v if x][:8]
    return []
