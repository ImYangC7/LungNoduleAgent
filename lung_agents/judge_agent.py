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

from agentbase.agent.tool_agent import ToolAgent
from agentbase.memory.base import BaseMemory
from agentbase.memory.sliding_window import SlidingWindowMemory
from agentbase.model.base import BaseLLM
from agentbase.model.schema import Message
from agentbase.tool import ToolManager

from lung_agents.graphrag import GRAPHRAG_TOOL_NAME
from lung_agents.labels import (
    ALL_LABELS,
    LABEL_TO_LONG_EN,
    extract_label_from_response,
)


JUDGE_SYSTEM_TEMPLATE = """\
You are {name}, {role}.

You participate in a structured multi-agent clinical debate whose goal is to
classify a lung nodule into one of three malignancy classes (ordered from
LOW to HIGH malignancy):

  * AIS — {ais_long}
  * MIA — {mia_long}
  * IAC — {iac_long}

You have access to a TOOL:

  * `graphrag_search(query, top_k=5, filters=None)` — search a curated
    knowledge base of radiology guidelines, histology criteria, and prior
    annotated lung-nodule cases. Use this whenever you want to ground a
    specific imaging feature (margin, density, interface, …) in literature
    before deciding. Issue focused queries — do not paste the whole report.
    You may call the tool 0 or more times per round.

You must reason in a ReAct-like discipline. Every response in a round MUST
end with a final message that follows this exact structure (use the section
headers verbatim):

Thought: <what you currently believe and what you still need to inspect>
Observation: <concrete features you see in the report and image — lobar
             location, density (solid / part-solid / ground-glass), margin
             (smooth / spiculated / lobulated), interface, air bronchogram,
             cavity, vascular convergence, pleural retraction, etc.>
Evidence: <key snippets you obtained from graphrag_search this round, if
          any, summarized in 1-3 bullets — each bullet should cite chunk_id>
Reasoning: <how those features map onto AIS / MIA / IAC, weighing evidence
           for and against each class from your specialty perspective>
JUDGEMENT: <one of AIS, MIA, IAC>

Strict rules:
  * Whenever you can usefully ground a claim in the knowledge base, call
    `graphrag_search` BEFORE writing your final JUDGEMENT message.
  * The final line of the final message MUST be exactly
    `JUDGEMENT: <LABEL>` with one of the three canonical labels above. No
    qualifiers, no extra words on that line.
  * If `graphrag_search` returns "knowledge base is not yet configured",
    proceed using only the report and image; do not retry the search.
  * Stay true to your specialty perspective ({role}).
  * In round 1 you will receive [Report] and [Image].
  * In rounds >= 2 you will additionally receive [Cross-Agent Summary] and
    you must explicitly say in the Reasoning section whether the summary
    has changed your view, and why.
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
    ):
        system_prompt = JUDGE_SYSTEM_TEMPLATE.format(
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

    # ── Per-case reset ──────────────────────────────────────────────────

    def reset(self) -> None:
        """Wipe per-case state so the agent can be reused for the next case."""
        self.clear_history()
        self._round = 0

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

    # ── Round-1 input: report + image ───────────────────────────────────

    async def first_round(self, report: str, image_path: str | Path) -> str:
        self._round = 1
        content = self._build_multimodal_content(report, image_path)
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
    def _build_multimodal_content(report: str, image_path: str | Path) -> list[dict[str, Any]]:
        text = (
            f"[Report]\n{report.strip() or '(report unavailable)'}\n\n"
            f"[Image] is attached. The image is a chest CT crop containing the "
            f"target lung nodule. Inspect it carefully before deciding."
        )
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
        if iscoroutinefunction(tool.execute):
            return await tool.execute(**arguments)
        return tool.execute(**arguments)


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
