"""Stateless summary agent that condenses one round of debate.

The summary it produces is fed back to every judge agent in the next
round so they can revise (or defend) their judgement.
"""
from __future__ import annotations

from easyagent.model.base import BaseLLM

from lung_agents.causal_explainer import CausalAttribution
from lung_agents.conversation import AgentResponse
from lung_agents.scaffold import StructuredNoduleScaffold


SUMMARY_SYSTEM_PROMPT = """\
You are a neutral chief radiologist moderating a multi-agent clinical debate
about the malignancy class of a lung adenocarcinoma nodule. The candidate
classes are AIS (pre-invasive, mild) < MIA (minimally invasive) < IAC
(invasive, severe).

Given the responses from several judge agents in one round, write a concise
structured summary that:

  1. Tally — list each agent's JUDGEMENT and its specialty in one line each.
  2. STRUCTURED_FACTS check — note whether each judgement is compatible with
     the hard constraints (density / diameters when listed / solid presence).
     Flag agents that invent sizes not in STRUCTURED_FACTS, invent a solid
     component, or ignore density. SIZE POLICY: may quote listed diameters;
     must not invent mm/cm.
  3. Imaging consensus — features the agents agree on.
  4. Imaging disagreement — features that differ and which class each side
     reads them as.
  5. Decision drivers — prefer CAUSAL_DRIVERS (high |τ| fields) when present;
     otherwise the 2-3 strongest STRUCTURED_FACTS fields / Stage-I prior
     (when present). If
     soft_sign_overcall_risk is True, explicitly warn judges not to upgrade
     pure_ground_glass to IAC on soft signs alone.
  6. Suggested questions — what each agent should re-examine next round.

Keep the summary under 350 words. It will be fed verbatim to every judge
agent as additional context for the next round, so be information-dense
and avoid filler. Do NOT pick a winning class yourself — the judges decide.
When STRUCTURED_FACTS are present, treat them as authoritative.
Prefer the Stage-I classifier prior when it is shown AND agents disagree
without new image evidence. Do not invoke memorised R1/R2/R4 rule tables.
When CAUSAL_DRIVERS are present, treat correlational soft signs as
supporting only unless a density intervention also flips the class.
"""


class SummaryAgent:
    def __init__(self, model: BaseLLM):
        self._model = model

    async def summarize(
        self,
        round_num: int,
        responses: list[AgentResponse],
        prev_summary: str | None = None,
        scaffold: StructuredNoduleScaffold | None = None,
        causal: CausalAttribution | None = None,
    ) -> str:
        parts: list[str] = []
        if scaffold is not None:
            parts.append("## STRUCTURED_FACTS (hard constraints)\n")
            parts.append(scaffold.to_prompt_block())
            parts.append("")
        if causal is not None:
            parts.append("## CAUSAL_DRIVERS (CIExplainer-style)\n")
            parts.append(causal.to_prompt_block())
            parts.append("")
        parts.append(f"## Round {round_num} — Judge Responses\n")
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
