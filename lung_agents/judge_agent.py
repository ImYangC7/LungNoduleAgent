"""ReAct-style judge agent for lung nodule malignancy classification.

Each :class:`JudgeAgent` keeps its own long-horizon memory (sliding window
over message history) so that across multiple debate rounds it can:

  * remember its own prior reasoning/judgements
  * remember the report and image it was given in round 1 (no re-uploading)
  * incorporate the cross-agent summary it receives in subsequent rounds
  * call ``graphrag_search`` zero or more times per round to fetch
    authoritative snippets before committing to a JUDGEMENT

Each round drives an inner ReAct loop:

    user-input  -->  [LLM thinks ──┐
                       │           │ tool_call?
                       │           ▼
                       │      execute graphrag_search, append observation
                       │           │
                       │ <─────────┘  (loop, max ``react_iters`` times)
                       ▼
                JUDGEMENT line emitted → return content
"""
from __future__ import annotations

import base64
import mimetypes
from inspect import iscoroutinefunction
from pathlib import Path
from typing import Any

from easyagent.agent.tool_agent import ToolAgent
from easyagent.memory.base import BaseMemory
from easyagent.memory.sliding_window import SlidingWindowMemory
from easyagent.model.base import BaseLLM
from easyagent.model.schema import Message
from easyagent.tool import ToolManager

from lung_agents.graphrag import GRAPHRAG_TOOL_NAME
from lung_agents.labels import (
    ALL_LABELS,
    LABEL_TO_LONG_EN,
    extract_label_from_response,
)
from lung_agents.scaffold import StructuredNoduleScaffold


JUDGE_SYSTEM_TEMPLATE = """\
You are {name}, {role}.

You participate in a structured multi-agent clinical debate whose goal is to
classify a lung nodule into one of three malignancy classes (ordered from
LOW to HIGH malignancy):

  * AIS — {ais_long}
  * MIA — {mia_long}
  * IAC — {iac_long}

Optional TOOL (only if exposed in this session):

  * `graphrag_search(query, axis=None, top_k=None, filters=None)` — search
    an external knowledge base. Use ONLY for guideline wording about
    features already in STRUCTURED_FACTS / the report. Do NOT invent
    findings. If the tool is not available, skip it entirely.

You must reason in a ReAct-like discipline. Every response in a round MUST
end with a final message that follows this exact structure (use the section
headers verbatim):

Thought: <what you currently believe and what you still need to inspect>
Observation: <features from STRUCTURED_FACTS first, then any compatible
             details from the report/image>
Evidence: <optional; only if you called graphrag_search — else write "none">
Reasoning: <how STRUCTURED_FACTS (and Stage-I prior when present) map onto
           AIS / MIA / IAC from your specialty; revise prior only with
           clear image evidence>
Drivers:
  - field: <scaffold field name>, value: <value>, note: <brief reason>
  - field: …, value: …, note: …
JUDGEMENT: <one of AIS, MIA, IAC>

Strict rules:
  * SIZE POLICY: use long/short diameter and solid-component values from
    STRUCTURED_FACTS when present; never invent or estimate mm/cm that
    are not listed. Cite those sizes in Drivers when they affect the label.
  * If [STRUCTURED_FACTS — HARD CONSTRAINTS] is present, density,
    diameters (when listed), soft signs, absences, and the Stage-I
    classifier prior (when present) are authoritative facts — never
    invent or overwrite them. Prefer the Stage-I prior as the default
    label only when it is shown; otherwise rely on STRUCTURED_FACTS and
    the image evidence.
  * Do NOT apply memorised R1/R1b/R2/R4 decision-rule tables, and do not
    cite those rule IDs in Drivers.
  * Soft signs must NOT upgrade pure_ground_glass to IAC, and must NOT
    invent measurements.
  * Absence findings listed in STRUCTURED_FACTS are positive evidence
    (e.g. no air bronchogram), not missing data.
  * Call `graphrag_search` only when the tool is available; otherwise
    proceed with STRUCTURED_FACTS / report / image alone.
  * The final line of the final message MUST be exactly
    `JUDGEMENT: <LABEL>` with one of the three canonical labels above. No
    qualifiers, no extra words on that line.
  * Stay true to your specialty perspective ({role}).
  * In round 1 you will receive [STRUCTURED_FACTS] (when available),
    [Report], and [Image].
  * In rounds >= 2 you will additionally receive [Cross-Agent Summary] and
    you must explicitly say in the Reasoning section whether the summary
    has changed your view, and why.
  * Be decisive: even if uncertain, commit to the most plausible label.
  * Drivers must cite at least one STRUCTURED_FACTS field when the
    scaffold is present.

{extra_instructions}
"""

# Ablation: report + image + GraphRAG only (no STRUCTURED_FACTS / priors /
# hand-rule tables injected into the prompt).
JUDGE_SYSTEM_TEMPLATE_RAG_ONLY = """\
You are {name}, {role}.

Classify a lung nodule into one of three malignancy classes (LOW → HIGH):

  * AIS — {ais_long}
  * MIA — {mia_long}
  * IAC — {iac_long}

Available TOOL (use it for guideline / knowledge evidence):

  * `graphrag_search(query, axis=None, top_k=None, filters=None)` — search
    the external knowledge base about imaging features you observe in the
    report or image. Do NOT invent findings that are not in the report or
    image. If the tool is unavailable, decide from report + image alone.

Every response MUST end with this exact structure:

Thought: <what you believe and what to check next>
Observation: <key findings from the report and/or image>
Evidence: <GraphRAG snippets if you called the tool; else "none">
Reasoning: <how report + image + RAG map to AIS / MIA / IAC from your specialty>
Drivers:
  - field: <report or image feature>, value: <value>, note: <brief reason>
  - field: …, value: …, note: …
JUDGEMENT: <one of AIS, MIA, IAC>

Strict rules:
  * Decide only from [Report], [Image], and optional `graphrag_search`.
  * Do NOT invent measurements, density, or soft signs absent from the
    report/image.
  * Do NOT apply memorised R1/R1b/R2/R4 decision-rule tables.
  * The final line MUST be exactly `JUDGEMENT: <LABEL>`.
  * Stay true to your specialty perspective ({role}).
  * Be decisive: even if uncertain, commit to the most plausible label.

{extra_instructions}
"""

_manager = ToolManager()


class JudgeAgent(ToolAgent):
    """A judge with persistent per-case memory, GraphRAG tool, ReAct loop."""

    def __init__(
        self,
        name: str,
        role: str,
        model: BaseLLM,
        extra_instructions: str = "",
        memory: BaseMemory | None = None,
        tools: list[str] | None = None,
        react_iters: int = 6,
        rag_only: bool = False,
    ):
        template = (
            JUDGE_SYSTEM_TEMPLATE_RAG_ONLY if rag_only else JUDGE_SYSTEM_TEMPLATE
        )
        system_prompt = template.format(
            name=name,
            role=role,
            ais_long=LABEL_TO_LONG_EN["AIS"],
            mia_long=LABEL_TO_LONG_EN["MIA"],
            iac_long=LABEL_TO_LONG_EN["IAC"],
            extra_instructions=(
                f"Specialty focus instructions:\n{extra_instructions}"
                if extra_instructions
                else ""
            ),
        )
        super().__init__(
            model=model,
            system_prompt=system_prompt,
            tools=tools if tools is not None else [GRAPHRAG_TOOL_NAME],
            memory=memory or SlidingWindowMemory(max_messages=80),
        )
        self.name = name
        self.role = role
        self._round = 0
        self._react_iters = react_iters
        self._rag_only = rag_only
        # Bound per case in first_round so graphrag_search can auto-inject
        # STRUCTURED_FACTS filters even when the LLM omits them.
        self._case_scaffold: StructuredNoduleScaffold | None = None

    # ── BaseAgent contract: generic single-turn entry ───────────────────

    async def run(self, user_input: str | dict[str, Any] | list[dict[str, Any]]) -> str:  # type: ignore[override]
        """Generic entry point — appends ``user_input`` and runs the ReAct loop.

        The orchestrator does NOT use this; it calls
        :meth:`first_round` / :meth:`next_round` directly so the prompt
        for round 1 vs. round k is different. ``run`` exists to satisfy
        the :class:`BaseAgent` abstract contract and to let the agent be
        used stand-alone for debugging.
        """
        self.add_message(Message.user(user_input))
        return await self._react_loop()

    # ── Round-1 input: report + image (+ optional scaffold) ─────────────

    async def first_round(
        self,
        report: str,
        image_path: str | Path,
        scaffold: StructuredNoduleScaffold | None = None,
    ) -> str:
        self._round = 1
        self._case_scaffold = scaffold
        content = self._build_multimodal_content(
            report, image_path, scaffold=scaffold
        )
        self.add_message(Message.user(content))
        return await self._react_loop()

    # ── Subsequent rounds (summary mode) ────────────────────────────────

    async def next_round(self, summary: str) -> str:
        """Legacy summary-mediated debate: a moderator-condensed view of the
        previous round is fed back to every judge. Kept for back-compat /
        ablation; the orchestrator's ``debate_style="summary"`` path uses it.
        """
        self._round += 1
        text = (
            f"[Cross-Agent Summary — Round {self._round - 1}]\n{summary}\n\n"
            "Reconsider your judgement in light of the summary above. You may "
            "REVISE or KEEP your previous JUDGEMENT, but you must justify it "
            "in your Reasoning section. You may call graphrag_search again if "
            "the discussion exposed a gap in your evidence. Follow the same "
            "Thought / Observation / Evidence / Reasoning / JUDGEMENT format."
        )
        self.add_message(Message.user(text))
        return await self._react_loop()

    # ── Subsequent rounds (cross-talk / Du-et-al. mode) ─────────────────

    async def next_round_cross_talk(
        self, others: list[dict[str, str]]
    ) -> str:
        """Du et al. (2023) style critique-and-update step.

        Each judge receives the *full raw* responses of every OTHER judge
        from the previous round (no summary, no moderator) and is asked
        to (1) critique each one specifically, (2) decide whether the
        cross-talk changes its mind, (3) re-emit its own JUDGEMENT.

        Parameters
        ----------
        others :
            List of ``{"name": str, "role": str, "content": str}`` dicts —
            one per peer agent, NOT including this judge itself.
        """
        self._round += 1
        prev_round = self._round - 1

        blocks: list[str] = [
            f"[Round {prev_round} — Other Specialists' Full Reasoning]",
            "",
            "Below are the complete responses from the other specialists in "
            "the previous round. Each is identified by name and role.",
            "",
        ]
        for peer in others:
            blocks.append(f"--- {peer['name']} ({peer['role']}) ---")
            blocks.append(peer["content"].strip())
            blocks.append("")

        blocks.append(
            "Now perform the following critique-and-update step:\n"
            "  1. For EACH other specialist above, in one short bullet, say "
            "whether you AGREE or DISAGREE with their JUDGEMENT and cite the "
            "specific imaging feature or rule that supports your view.\n"
            "  2. Decide whether their reasoning changes your own answer. "
            "You may KEEP or REVISE your previous JUDGEMENT — both are fine "
            "— but state explicitly which one you are doing and why.\n"
            "  3. Stay true to your specialty perspective; do not just "
            "average opinions. The point of the debate is principled "
            "disagreement, not consensus-seeking for its own sake.\n"
            "\n"
            "Your response MUST again follow the standard format and end "
            "with the exact line `JUDGEMENT: <AIS|MIA|IAC>`. Add a new "
            "section `Critique:` with the per-peer bullets from step 1, "
            "placed BETWEEN `Evidence:` and `Reasoning:`."
        )

        self.add_message(Message.user("\n".join(blocks)))
        return await self._react_loop()

    # ── Inner ReAct loop ────────────────────────────────────────────────

    async def _react_loop(self) -> str:
        """Drive the LLM until it emits a parseable JUDGEMENT line.

        Each iteration: ask the model, optionally execute its tool calls,
        check whether the assistant content already contains a JUDGEMENT.
        Falls back to a nudge after the first stuck iteration.
        """
        last_content = ""
        nudged = False

        for _ in range(self._react_iters):
            msgs = self._build_messages()
            kwargs: dict[str, Any] = {}
            schema = self._get_tools_schema()
            if schema:
                kwargs["tools"] = schema

            response = await self._model.call_with_history(msgs, **kwargs)

            formatted_calls = (
                self._format_tool_calls(response.tool_calls)
                if response.tool_calls
                else None
            )
            self.add_message(
                Message.assistant(response.content or "", formatted_calls)
            )
            last_content = response.content or last_content

            # Execute any tool calls and feed observations back
            if response.tool_calls:
                for tc in response.tool_calls:
                    result = await self._execute_tool(tc.name, tc.arguments)
                    self.add_message(Message.tool(result, tc.id))
                # Continue the loop so the model can read the tool output
                continue

            # No tool calls — does the content commit to a JUDGEMENT?
            if extract_label_from_response(response.content or ""):
                return response.content or ""

            # Stuck: nudge once, then accept whatever comes next
            if not nudged:
                nudged = True
                self.add_message(
                    Message.user(
                        "You did not produce a JUDGEMENT line. Either call "
                        "graphrag_search to gather more evidence, or output "
                        "your final response ending with the exact line "
                        "`JUDGEMENT: <AIS|MIA|IAC>`."
                    )
                )
                continue
            return response.content or last_content

        return last_content

    # ── Multimodal user-content builder ─────────────────────────────────

    @staticmethod
    def _build_multimodal_content(
        report: str,
        image_path: str | Path,
        scaffold: StructuredNoduleScaffold | None = None,
    ) -> list[dict[str, Any]]:
        parts: list[str] = []
        if scaffold is not None:
            parts.append(scaffold.to_prompt_block())
            parts.append("")
        parts.append(f"[Report]\n{report.strip() or '(report unavailable)'}")
        parts.append("")
        if scaffold is not None:
            parts.append(
                "[Image] is attached. The image is a chest CT crop containing "
                "the target lung nodule. Use it to confirm morphology that is "
                "compatible with STRUCTURED_FACTS; do not invent measurements "
                "that contradict the scaffold."
            )
        else:
            parts.append(
                "[Image] is attached. The image is a chest CT crop containing "
                "the target lung nodule. Use it together with the report and "
                "optional graphrag_search; do not invent findings absent from "
                "the report or image."
            )
        text = "\n".join(parts)
        return [
            {"type": "text", "text": text},
            {
                "type": "image_url",
                "image_url": {"url": _path_to_data_url(image_path)},
            },
        ]

    # ── Utilities exposed to the orchestrator ───────────────────────────

    @staticmethod
    def parse_judgement(content: str) -> str | None:
        return extract_label_from_response(content)

    @staticmethod
    def label_set() -> tuple[str, ...]:
        return ALL_LABELS

    # ── Override async-aware tool exec (parent uses module manager) ─────
    async def _execute_tool(self, name: str, arguments: dict[str, Any]) -> str:  # type: ignore[override]
        tool = _manager.get(name)
        if not tool:
            return f"Tool '{name}' not found"
        args = dict(arguments or {})
        if name == GRAPHRAG_TOOL_NAME:
            args = self._inject_scaffold_filters(args)
        if iscoroutinefunction(tool.execute):
            return await tool.execute(**args)
        return tool.execute(**args)

    def _inject_scaffold_filters(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Merge STRUCTURED_FACTS into graphrag_search filters.

        LLM-supplied keys win on conflict only when they are non-empty;
        density / soft_signs / absences from the case scaffold fill gaps
        so axis RAG and causal gating always see the true case facts.
        """
        scaffold = self._case_scaffold
        if scaffold is None:
            return arguments

        facts = {
            "case_id": scaffold.case_id,
            "density": scaffold.density,
            "soft_signs": list(scaffold.soft_signs),
            "absences": list(scaffold.absences),
        }
        if scaffold.lobe:
            facts["lobe"] = scaffold.lobe

        filters = dict(arguments.get("filters") or {})
        # Top-level convenience keys the model sometimes emits.
        for key in ("density", "soft_signs", "absences", "lobe", "case_id"):
            if key in arguments and arguments[key] not in (None, "", []):
                filters.setdefault(key, arguments[key])

        for key, value in facts.items():
            if value in (None, "", []):
                continue
            if key not in filters or filters[key] in (None, "", []):
                filters[key] = value

        nested = filters.get("facts")
        if not isinstance(nested, dict):
            nested = {}
        for key, value in facts.items():
            if value in (None, "", []):
                continue
            if key not in nested or nested[key] in (None, "", []):
                nested[key] = value
        filters["facts"] = nested

        out = dict(arguments)
        out["filters"] = filters
        return out

    def clear_history(self) -> None:  # type: ignore[override]
        """Wipe memory and the bound case scaffold between cases."""
        self._case_scaffold = None
        super().clear_history()



# ── Image helpers (mirrors easyagent.agent.react_agent) ────────────────

def _path_to_data_url(path_value: str | Path) -> str:
    path = Path(str(path_value)).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Image path not found: {path}")
    mime_type, _ = mimetypes.guess_type(path.name)
    mime_type = mime_type or "image/png"
    data = path.read_bytes()
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"
