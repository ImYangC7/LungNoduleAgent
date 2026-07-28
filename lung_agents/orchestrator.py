"""Debate orchestrator: runs N judges + 1 summary agent until half agree.

Lifecycle for one case (:class:`~lung_agents.dataset.LungCase`):

    for round in 1..max_rounds:
        parallel: each judge produces a ReAct-style response
        extract JUDGEMENT from each response
        if mode_count >= half_majority_threshold(N):
            return consensus label
        summary_agent summarizes the round
        inject summary into every judge's memory via JudgeAgent.next_round

Notes on memory:
  * Each :class:`JudgeAgent` owns an independent SlidingWindowMemory — its
    history (including the image from round 1) is preserved across rounds.
  * The summary is appended as a new user turn inside each judge's memory,
    so the judge can cite it in its reasoning while still having access to
    the original report/image.
  * Clearing state between cases is done by calling :meth:`reset_for_case`.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass

from lung_agents.causal_explainer import CausalAttribution, attribute_scaffold
from lung_agents.conversation import (
    AgentResponse,
    ConversationStore,
    RoundRecord,
    half_majority_threshold,
)
from lung_agents.dataset import LungCase
from lung_agents.g2texplainer import render_causal_narrative
from lung_agents.graphrag.config import reset_case_causal, set_case_causal
from lung_agents.judge_agent import JudgeAgent
from lung_agents.summary_agent import SummaryAgent


@dataclass
class DebateResult:
    case_id: str
    gt_label: str | None
    predicted_label: str | None   # None if no consensus
    consensus_round: int | None
    rounds_taken: int
    conversation: ConversationStore
    causal_attribution: CausalAttribution | None = None
    causal_narrative: str | None = None

    def is_correct(self) -> bool | None:
        if self.gt_label is None or self.predicted_label is None:
            return None
        return self.gt_label == self.predicted_label


class DebateOrchestrator:
    """Runs the debate loop for a single case.

    Two interaction styles are supported:

    * ``debate_style="summary"`` — legacy moderator path. After each round
      a SummaryAgent condenses the four responses into a single brief and
      every judge receives the same summary in the next round.

    * ``debate_style="cross"`` — Du et al. (2023) cross-talk path. There
      is no moderator. Each judge in round k>=2 receives the *full raw*
      responses of every OTHER judge from round k-1 plus a critique-and-
      update prompt. This is the recommended mode and now the default.

    ``early_stop`` controls whether the loop bails out the moment a half
    majority is reached. Disable it (``early_stop=False``) when you want
    to actually exercise the debate dynamics, e.g. for an ablation.

    When ``causal_explain=True`` (default) and the case has a scaffold,
    a CIExplainer-style attribution + G2TeXPlainer narrative are attached
    to :class:`DebateResult` after the final label is known.
    """

    def __init__(
        self,
        judges: list[JudgeAgent],
        summary_agent: SummaryAgent | None = None,
        max_rounds: int = 4,
        verbose: bool = False,
        debate_style: str = "cross",
        early_stop: bool = True,
        serial_judges: bool = False,
        request_interval: float = 0.0,
        causal_explain: bool = True,
        causal_top_l: int = 5,
        causal_n_samples: int = 10,
    ):
        if len(judges) < 2:
            raise ValueError("Need at least 2 judges for a debate.")
        if debate_style not in ("cross", "summary"):
            raise ValueError(
                f"debate_style must be 'cross' or 'summary', got "
                f"{debate_style!r}"
            )
        if debate_style == "summary" and summary_agent is None:
            raise ValueError(
                "debate_style='summary' requires a SummaryAgent instance"
            )
        if request_interval < 0:
            raise ValueError("request_interval must be non-negative")
        self.judges = judges
        self.summary_agent = summary_agent
        self.max_rounds = max_rounds
        self.verbose = verbose
        self.debate_style = debate_style
        self.early_stop = early_stop
        self.serial_judges = serial_judges
        self.request_interval = request_interval
        self.causal_explain = causal_explain
        self.causal_top_l = causal_top_l
        self.causal_n_samples = causal_n_samples
        self.threshold = half_majority_threshold(len(judges))

    def _attach_causal(
        self, case: LungCase, result: DebateResult
    ) -> DebateResult:
        if not self.causal_explain or case.scaffold is None:
            return result
        attr = attribute_scaffold(
            case.scaffold,
            predicted_label=result.predicted_label,
            top_l=self.causal_top_l,
            n_samples=self.causal_n_samples,
        )
        narrative = render_causal_narrative(
            case.scaffold, attr, commit_label=result.predicted_label
        )
        result.causal_attribution = attr
        result.causal_narrative = narrative
        self._log(f"  [Causal]\n{attr.to_prompt_block()}")
        self._log(f"  [G2TeX]\n{narrative}")
        return result

    # ── Per-case reset ──────────────────────────────────────────────────

    def reset_for_case(self) -> None:
        """Wipe every judge's memory so the next case starts fresh."""
        for judge in self.judges:
            judge.clear_history()
            judge._round = 0  # reset internal round counter

    async def _run_judges(self, coros: list) -> list[str]:
        """Run a round of judges, optionally issuing requests one at a time.

        Case-level ``--concurrency 1`` does not limit the original
        ``asyncio.gather`` call below: three judges still hit a provider
        simultaneously. Serial mode preserves response ordering and debate
        semantics while avoiding that burst.
        """
        if not self.serial_judges:
            return await asyncio.gather(*coros)

        outputs: list[str] = []
        for index, coro in enumerate(coros):
            if index and self.request_interval:
                await asyncio.sleep(self.request_interval)
            outputs.append(await coro)
        return outputs

    # ── Main entry point ────────────────────────────────────────────────

    async def run(self, case: LungCase) -> DebateResult:
        self.reset_for_case()
        conversation = ConversationStore(case_id=case.case_id)
        self._log(f"\n{'=' * 72}\n  Case {case.case_id}  (GT: {case.gt_label})\n{'=' * 72}")
        self._log(f"  Judges   : {', '.join(j.name for j in self.judges)}")
        self._log(f"  Threshold: {self.threshold}/{len(self.judges)} agents to agree")

        # Bind CIExplainer attribution for GraphRAG post-gating in this
        # asyncio task (safe under --concurrency N via ContextVar).
        causal_token = None
        if self.causal_explain and case.scaffold is not None:
            pre_attr = attribute_scaffold(
                case.scaffold,
                predicted_label=None,
                top_l=self.causal_top_l,
                n_samples=self.causal_n_samples,
            )
            causal_token = set_case_causal(pre_attr)
            self._log(
                f"  Causal gate: soft_sign_overcall_risk="
                f"{pre_attr.soft_sign_overcall_risk} "
                f"baseline={pre_attr.baseline_label}"
            )

        try:
            return await self._run_debate(case, conversation)
        finally:
            reset_case_causal(causal_token)

    async def _run_debate(
        self, case: LungCase, conversation: ConversationStore
    ) -> DebateResult:
        prev_summary: str | None = None
        prev_responses: list[AgentResponse] | None = None  # for cross mode

        for round_num in range(1, self.max_rounds + 1):
            self._log(f"\n--- Round {round_num} ---")

            # Step 1: every judge speaks in parallel. The round-1 input is
            # always [report+image]; round k>=2 depends on debate_style.
            if round_num == 1:
                coros = [
                    judge.first_round(
                        case.report, case.image_path, scaffold=case.scaffold
                    )
                    for judge in self.judges
                ]
            elif self.debate_style == "cross":
                # Each judge gets a different message: the OTHER judges'
                # raw responses from the previous round.
                assert prev_responses is not None
                coros = [
                    judge.next_round_cross_talk(
                        others=[
                            {
                                "name": r.agent_name,
                                "role": r.role,
                                "content": r.content,
                            }
                            for r in prev_responses
                            if r.agent_name != judge.name
                        ]
                    )
                    for judge in self.judges
                ]
            else:  # summary mode
                assert prev_summary is not None
                coros = [
                    judge.next_round(prev_summary) for judge in self.judges
                ]

            raw_contents = await self._run_judges(coros)

            # Step 2: parse judgements and build per-agent response records
            responses: list[AgentResponse] = []
            for judge, content in zip(self.judges, raw_contents):
                label = JudgeAgent.parse_judgement(content)
                responses.append(
                    AgentResponse(
                        agent_name=judge.name,
                        role=judge.role,
                        content=content,
                        judgement=label,
                    )
                )
                self._log_agent(judge.name, label, content)

            tmp_record = RoundRecord(
                round_num=round_num, responses=responses, summary=""
            )
            tally = tmp_record.vote_tally()
            winner = tmp_record.majority_label(self.threshold)
            self._log(
                f"  Tally: {dict(tally)}  |  threshold={self.threshold}  "
                f"early_stop={self.early_stop}"
            )

            # Step 3: early stop check (gated by self.early_stop)
            if self.early_stop and winner is not None:
                conversation.add_round(tmp_record)
                conversation.final_label = winner
                conversation.consensus_round = round_num
                self._log(
                    f"  >>> CONSENSUS on {winner} in round {round_num}"
                )
                return self._attach_causal(
                    case,
                    DebateResult(
                        case_id=case.case_id,
                        gt_label=case.gt_label,
                        predicted_label=winner,
                        consensus_round=round_num,
                        rounds_taken=round_num,
                        conversation=conversation,
                    ),
                )

            # Step 4: if this was the last round, take the plurality (or
            # the winner if early-stop was off but they happen to agree).
            if round_num == self.max_rounds:
                conversation.add_round(tmp_record)
                final = winner if winner is not None else (
                    tally.most_common(1)[0][0] if tally else None
                )
                conversation.final_label = final
                conversation.consensus_round = (
                    round_num if winner is not None else None
                )
                self._log(
                    f"  >>> Final after {round_num} rounds: {final} "
                    f"(consensus={winner is not None})"
                )
                return self._attach_causal(
                    case,
                    DebateResult(
                        case_id=case.case_id,
                        gt_label=case.gt_label,
                        predicted_label=final,
                        consensus_round=(
                            round_num if winner is not None else None
                        ),
                        rounds_taken=round_num,
                        conversation=conversation,
                    ),
                )

            # Step 5: prepare the next round.
            if self.debate_style == "summary":
                causal = None
                if self.causal_explain and case.scaffold is not None:
                    # Pre-commit attribution (rule baseline); predicted_label
                    # unknown until consensus — still useful for soft-sign
                    # over-call warnings in the moderator brief.
                    causal = attribute_scaffold(
                        case.scaffold,
                        predicted_label=winner,
                        top_l=self.causal_top_l,
                        n_samples=self.causal_n_samples,
                    )
                    set_case_causal(causal)
                summary = await self.summary_agent.summarize(
                    round_num=round_num,
                    responses=responses,
                    prev_summary=prev_summary,
                    scaffold=case.scaffold,
                    causal=causal,
                )
                tmp_record.summary = summary
                prev_summary = summary
                self._log(f"  [Summary]\n{summary}")
            else:
                # Cross mode: no summary, just hand the raw responses
                # forward via prev_responses.
                prev_responses = responses

            conversation.add_round(tmp_record)

        # unreachable — the max_rounds branch above returns
        raise RuntimeError("debate loop exited unexpectedly")

    # ── Logging helpers ─────────────────────────────────────────────────

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    def _log_agent(self, name: str, label: str | None, content: str) -> None:
        if not self.verbose:
            return
        preview = content.strip().replace("\n", " ")
        if len(preview) > 280:
            preview = preview[:280] + "..."
        print(f"  [{name}] -> {label}  |  {preview}")
