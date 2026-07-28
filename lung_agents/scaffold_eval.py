"""Feature-level / scaffold evaluation (RIDE CRCM-style clinical metrics).

Computes how often STRUCTURED_FACTS support the ground-truth label via the
IASLC rule table, without calling an LLM. Useful as an upper-bound check on
Stage-I information quality.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable

from lung_agents.labels import ALL_LABELS
from lung_agents.scaffold import StructuredNoduleScaffold


@dataclass
class ScaffoldEvalStats:
    n: int = 0
    rule_agree_gt: int = 0          # suggested_rule label == GT
    rule_inconclusive: int = 0      # suggested_rule is None
    rule_disagree_gt: int = 0
    by_gt: dict[str, Counter] = field(default_factory=dict)
    density_hist: Counter = field(default_factory=Counter)
    solid_known: int = 0
    solid_unknown_part_solid: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "rule_agree_gt": self.rule_agree_gt,
            "rule_inconclusive": self.rule_inconclusive,
            "rule_disagree_gt": self.rule_disagree_gt,
            "rule_agree_rate": (
                self.rule_agree_gt / self.n if self.n else 0.0
            ),
            "density_hist": dict(self.density_hist),
            "solid_known": self.solid_known,
            "solid_unknown_part_solid": self.solid_unknown_part_solid,
            "confusion_suggested_vs_gt": {
                gt: dict(c) for gt, c in self.by_gt.items()
            },
        }

    def format_report(self) -> str:
        lines = [
            "Scaffold / label-prior clinical metrics "
            "(Stage-I clf or R1/R2/R4; all NONE if --no-stage1-prior)",
            f"  cases                 : {self.n}",
            f"  rule agrees with GT   : {self.rule_agree_gt}/{self.n}"
            f" = {self.rule_agree_gt / self.n if self.n else 0:.3f}",
            f"  rule inconclusive     : {self.rule_inconclusive}",
            f"  rule disagrees GT     : {self.rule_disagree_gt}",
            f"  solid_component known : {self.solid_known}",
            f"  part_solid w/o solid  : {self.solid_unknown_part_solid}",
            f"  density hist          : {dict(self.density_hist)}",
        ]
        if self.by_gt:
            lines.append("  suggested × GT:")
            header = "        " + " ".join(f"{l:>5}" for l in (*ALL_LABELS, "NONE"))
            lines.append(header)
            for gt in ALL_LABELS:
                row = self.by_gt.get(gt, Counter())
                cells = " ".join(
                    f"{row.get(p, 0):>5}" for p in (*ALL_LABELS, "NONE")
                )
                lines.append(f"  {gt:<5} {cells}")
        return "\n".join(lines)


def accumulate_scaffold_eval(
    stats: ScaffoldEvalStats,
    scaffold: StructuredNoduleScaffold | None,
    gt_label: str | None,
) -> None:
    if scaffold is None or gt_label is None:
        return
    stats.n += 1
    stats.density_hist[scaffold.density] += 1
    if scaffold.solid_component_mm is not None:
        stats.solid_known += 1
    if (
        scaffold.density == "part_solid"
        and scaffold.solid_component_mm is None
    ):
        stats.solid_unknown_part_solid += 1

    suggested, _ = scaffold.suggested_rule()
    pred = suggested or "NONE"
    stats.by_gt.setdefault(gt_label, Counter())[pred] += 1
    if suggested is None:
        stats.rule_inconclusive += 1
    elif suggested == gt_label:
        stats.rule_agree_gt += 1
    else:
        stats.rule_disagree_gt += 1


def eval_scaffolds(
    pairs: Iterable[tuple[StructuredNoduleScaffold | None, str | None]],
) -> ScaffoldEvalStats:
    stats = ScaffoldEvalStats()
    for sc, gt in pairs:
        accumulate_scaffold_eval(stats, sc, gt)
    return stats
