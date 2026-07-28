"""Centralized model configuration for the lung_agents multi-agent system.

This module is the **single source of truth** for which LLM endpoint /
API key / model id every component uses. The default config file is
``lung_agents/config.yaml`` and is shaped like::

    defaults:
      api_base: https://newapi.deepwisdom.ai/v1
      api_key:  sk-...
      model:    gpt-4o
    roles:
      judge_agents:
        model: gpt-4o
      summary_agent:
        model: gpt-4o
      graphrag:
        llm:
          model: gpt-4o
        embedding:
          model: text-embedding-3-small

Per-role values inherit from ``defaults`` — only the fields that differ
need to be overridden in each role block.

Programmatic use::

    from lung_agents.settings import Settings
    settings = Settings.load()
    judge_model = settings.judge.litellm_model()
    summary_model = settings.summary.litellm_model()

The ``ModelSpec`` and ``Settings`` dataclasses are deliberately tiny —
this file is configuration plumbing, nothing more.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from easyagent.model.litellm_model import LiteLLMModel


DEFAULT_CONFIG_PATH = Path(__file__).parent / "config.yaml"


# ── ModelSpec ────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ModelSpec:
    """One concrete model endpoint: where to call, what key, which model."""

    api_base: str
    api_key: str
    model: str

    # ── Convenience constructors ────────────────────────────────────

    def litellm_model_id(self) -> str:
        """Return the model id with an explicit ``openai/`` provider prefix
        when one is missing, so litellm routes through the OpenAI-compatible
        adapter rather than guessing the provider from the bare name.
        """
        if "/" in self.model:
            return self.model
        return f"openai/{self.model}"

    def litellm_model(self, **extra: Any) -> LiteLLMModel:
        """Build a fresh :class:`LiteLLMModel` bound to this endpoint.

        Extra ``**extra`` kwargs are forwarded straight to litellm so the
        caller can set things like ``temperature=0.0`` per role.
        """
        return LiteLLMModel(
            self.litellm_model_id(),
            api_base=self.api_base,
            api_key=self.api_key,
            **extra,
        )

    def to_env(self, prefix: str) -> dict[str, str]:
        """Render this spec as ``{PREFIX}_API_KEY``/``_API_BASE``/``_MODEL``."""
        return {
            f"{prefix}_API_KEY": self.api_key,
            f"{prefix}_API_BASE": self.api_base,
            f"{prefix}_MODEL": self.model,
        }


# ── Settings ─────────────────────────────────────────────────────────

@dataclass
class Settings:
    """Resolved per-role model specs.

    Build once at process start via :meth:`Settings.load`.
    """

    judge: ModelSpec
    summary: ModelSpec
    graphrag_llm: ModelSpec
    graphrag_embedding: ModelSpec
    raw: dict[str, Any] = field(default_factory=dict)
    source_path: Path | None = None

    # ── Loader ──────────────────────────────────────────────────────

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Settings":
        """Read ``config.yaml`` and resolve every role through the defaults."""
        cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
        if not cfg_path.exists():
            raise FileNotFoundError(
                f"lung_agents config not found at {cfg_path}. Copy "
                f"config.example.yaml to config.yaml and fill in your key."
            )
        raw = _load_yaml(cfg_path)
        defaults = raw.get("defaults") or {}
        roles = raw.get("roles") or {}

        def resolve(*role_chain: str) -> ModelSpec:
            """Walk roles.<a>.<b>... merging into defaults."""
            node: dict[str, Any] = {}
            cursor: Any = roles
            for key in role_chain:
                if not isinstance(cursor, dict):
                    cursor = {}
                    break
                cursor = cursor.get(key) or {}
            if isinstance(cursor, dict):
                node = cursor
            api_base = node.get("api_base") or defaults.get("api_base")
            api_key = node.get("api_key") or defaults.get("api_key")
            model = node.get("model") or defaults.get("model")
            missing = [
                name
                for name, val in (
                    ("api_base", api_base),
                    ("api_key", api_key),
                    ("model", model),
                )
                if not val
            ]
            if missing:
                raise ValueError(
                    f"role {'/'.join(role_chain)!r} in {cfg_path} is "
                    f"missing required fields: {missing}"
                )
            return ModelSpec(api_base=api_base, api_key=api_key, model=model)

        return cls(
            judge=resolve("judge_agents"),
            summary=resolve("summary_agent"),
            graphrag_llm=resolve("graphrag", "llm"),
            graphrag_embedding=resolve("graphrag", "embedding"),
            raw=raw,
            source_path=cfg_path,
        )

    # ── GraphRAG bridging ───────────────────────────────────────────

    def graphrag_env(self) -> dict[str, str]:
        """The env-var dict the graphrag workspace's settings.yaml expects.

        Both LLM and embedding models share the same key/base in our setup
        (single gateway), so we read from ``graphrag_llm`` for the auth
        fields and from ``graphrag_embedding`` only for the model id.
        """
        return {
            "GRAPHRAG_API_KEY": self.graphrag_llm.api_key,
            "GRAPHRAG_API_BASE": self.graphrag_llm.api_base,
            "GRAPHRAG_LLM_MODEL": self.graphrag_llm.model,
            "GRAPHRAG_EMBED_MODEL": self.graphrag_embedding.model,
        }

    def export_graphrag_env(self) -> None:
        """Inject :meth:`graphrag_env` into ``os.environ`` for the current
        process. Call this immediately before invoking any graphrag API
        (`graphrag.api.index.build_index`, `graphrag.api.query.local_search`,
        or our :class:`MicrosoftGraphRAGRetriever`).
        """
        os.environ.update(self.graphrag_env())

    def write_graphrag_dotenv(self, workspace_root: str | Path) -> Path:
        """Write a ``.env`` file inside the graphrag workspace.

        graphrag's CLI loads ``.env`` automatically when ``graphrag index``
        or ``graphrag query`` runs from a shell. We use this to keep the
        graphrag CLI working even when we are not driving it from Python.
        Returns the path written.
        """
        env_path = Path(workspace_root) / ".env"
        lines = [f"{k}={v}" for k, v in self.graphrag_env().items()]
        env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return env_path

    # ── Diagnostics ─────────────────────────────────────────────────

    def describe(self) -> str:
        def _redact(spec: ModelSpec) -> str:
            key = spec.api_key
            redacted = (key[:6] + "…" + key[-4:]) if len(key) > 12 else "<set>"
            return f"model={spec.model} base={spec.api_base} key={redacted}"

        lines = [
            f"lung_agents settings ({self.source_path}):",
            f"  judge_agents   : {_redact(self.judge)}",
            f"  summary_agent  : {_redact(self.summary)}",
            f"  graphrag.llm   : {_redact(self.graphrag_llm)}",
            f"  graphrag.embed : {_redact(self.graphrag_embedding)}",
        ]
        return "\n".join(lines)


# ── Internal helpers ────────────────────────────────────────────────

def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "PyYAML is required to read lung_agents/config.yaml. "
            "Install with `pip install pyyaml`."
        ) from exc
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} did not parse to a dict")
    return data
