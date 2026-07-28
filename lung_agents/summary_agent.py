"""Stateless summary agent that condenses one round of debate.

The summary it produces is fed back to every judge agent in the next
round so they can revise (or defend) their judgement.
"""
from __future__ import annotations

from agentbase.model.base import BaseLLM

from lung_agents.conversation import AgentResponse


SUMMARY_SYSTEM_PROMPT = """\
You are a neutral chief radiologist moderating a multi-agent clinical debate
about the malignancy class of a lung adenocarcinoma nodule. The candidate
classes are AIS (pre-invasive, mild) < MIA (minimally invasive) < IAC
(invasive, severe).

Given the responses from several judge agents in one round, write a concise
structured summary that:

  1. Tally — list each agent's JUDGEMENT and its specialty in one line each.
  2. Imaging consensus — features (density, margin, interface, etc.) the
     agents agree on.
  3. Imaging disagreement — features that differ between agents and which
     class each side reads them as.
  4. Decision drivers — the 2-3 strongest pieces of evidence that should
     decide the case.
  5. Suggested questions — what each agent should re-examine in the next
     round to converge.

Keep the summary under 350 words. It will be fed verbatim to every judge
agent as additional context for the next round, so be information-dense
and avoid filler. Do NOT pick a winning class yourself — the judges decide.
"""


class SummaryAgent:
    def __init__(self, model: BaseLLM):
        self._model = model

    async def summarize(
        self,
        round_num: int,
        responses: list[AgentResponse],
        prev_summary: str | None = None,
    ) -> str:
        parts: list[str] = [f"## Round {round_num} — Judge Responses\n"]
        for resp in responses:
            parts.append(
                f"### {resp.agent_name} ({resp.role}) → "
                f"JUDGEMENT: {resp.judgement or 'UNPARSED'}"
            )
            parts.append(resp.content.strip())
            parts.append("")
        if prev_summary:
            parts.append(f"## Previous Summary (Round {round_num - 1})")
            parts.append(prev_summary.strip())
        user_msg = "\n".join(parts)
        response = await self._model.call(
            user_prompt=user_msg,
            system_prompt=SUMMARY_SYSTEM_PROMPT,
        )
        return response.content
