"""Data structures used to record an entire multi-agent debate.

These are intentionally lightweight dataclasses (similar to those in the
existing ``multi_agent_discussion`` package) so the orchestrator can pass
state cleanly to the summary agent and to evaluation/serialization code.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from math import ceil


@dataclass
class AgentResponse:
    """One agent's complete response in one round."""

    agent_name: str
    role: str
    content: str             # full LLM output (Thought / Reasoning / Judgement)
    judgement: str | None    # canonical label (AIS/MIA/IAC) or None if unparseable


@dataclass
class RoundRecord:
    """One round of the debate: every judge's response + the round summary."""

    round_num: int
    responses: list[AgentResponse]
    summary: str

    # ── Voting helpers ──────────────────────────────────────────────────

    def judgements(self) -> list[str | None]:
        return [r.judgement for r in self.responses]

    def vote_tally(self) -> Counter:
        """Count votes (excluding agents that failed to commit to a label)."""
        return Counter(j for j in self.judgements() if j is not None)

    def majority_label(self, threshold: int) -> str | None:
        """Return the majority label if any class meets ``threshold`` votes.

        ``threshold`` is the number of agents that must agree for early stop.
        Ties are broken by the existing ``Counter.most_common`` ordering, which
        favors the first-seen label — but only one class can win at a strict
        ``> threshold-1`` cutoff for sane N.
        """
        tally = self.vote_tally()
        if not tally:
            return None
        label, count = tally.most_common(1)[0]
        return label if count >= threshold else None


@dataclass
class ConversationStore:
    """Append-only history of all rounds for one case."""

    case_id: str
    rounds: list[RoundRecord] = field(default_factory=list)
    final_label: str | None = None
    consensus_round: int | None = None

    def add_round(self, record: RoundRecord) -> None:
        self.rounds.append(record)

    def latest_summary(self) -> str | None:
        return self.rounds[-1].summary if self.rounds else None

    def to_text(self) -> str:
        lines: list[str] = [f"=== Case {self.case_id} ==="]
        for record in self.rounds:
            lines.append(f"\n--- Round {record.round_num} ---")
            for resp in record.responses:
                lines.append(f"\n[{resp.agent_name} | {resp.role}] -> {resp.judgement}")
                lines.append(resp.content)
            lines.append(f"\n[Summary]\n{record.summary}")
        if self.final_label is not None:
            lines.append(
                f"\n>>> FINAL: {self.final_label} (round {self.consensus_round})"
            )
        return "\n".join(lines)


def half_majority_threshold(n_agents: int) -> int:
    """Number of agreeing agents required to count as 'half-majority'.

    For N=4 this is 2; for N=3 it is 2; for N=5 it is 3 — i.e. ``ceil(N/2)``.
    """
    return ceil(n_agents / 2)
