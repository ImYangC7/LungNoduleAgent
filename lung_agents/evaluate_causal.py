#!/usr/bin/env python3
"""Offline CIExplainer / causal-gate quality report (no LLM).

Computes, over the eval JSONL:

  * rule / morphology-lean baseline vs GT (explanation fidelity proxy)
  * soft_sign_overcall_risk rate (pure GGN + soft signs)
  * part_solid morphology-lean distribution
  * how many DecisionAxis KB chunks a causal gate would drop

Example::

    python -m lung_agents.evaluate_causal \\
        --jsonl shenzhen_processed/lung_eval_split.jsonl \\
        --limit 309
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from lung_agents.causal_explainer import (
    attribute_scaffold,
    fidelity_vs_gt_rule,
    gate_evidence_chunks,
)
from lung_agents.dataset import LungDataset
from lung_agents.graphrag.decision_axis_kb import DecisionAxisRetriever
from lung_agents.graphrag.retriever import RetrievedChunk
from lung_agents.labels import ALL_LABELS


def _simulate_gate(attribution, retriever: DecisionAxisRetriever) -> dict[str, int]:
    """Apply causal gate to the full DecisionAxis KB; return keep/drop counts."""
    all_chunks: list[RetrievedChunk] = []
    for ch in retriever._chunks:  # noqa: SLF001 — offline diagnostic only
        all_chunks.append(
            RetrievedChunk(
                chunk_id=ch.chunk_id,
                text=ch.text,
                score=1.0,
                source="decision_axis_kb",
                metadata={"axis": ch.axis},
            )
        )
    kept = gate_evidence_chunks(all_chunks, attribution)
    return {
        "kb_chunks": len(all_chunks),
        "kept": len(kept),
        "dropped": len(all_chunks) - len(kept),
    }


def evaluate(cases) -> dict[str, Any]:
    n = 0
    overcall = 0
    fidelity_ok = 0
    fidelity_n = 0
    baseline_counts: Counter[str] = Counter()
    gt_vs_baseline: Counter[str] = Counter()
    density_by_gt: dict[str, Counter[str]] = {lab: Counter() for lab in ALL_LABELS}
    part_solid_lean: Counter[str] = Counter()
    gate_drop_total = 0
    gate_keep_total = 0
    gate_cases = 0
    disagreement_examples: list[dict[str, Any]] = []

    retriever = DecisionAxisRetriever()

    for case in cases:
        if case.scaffold is None:
            continue
        n += 1
        attr = attribute_scaffold(case.scaffold, predicted_label=None)
        baseline = attr.baseline_label or "None"
        baseline_counts[baseline] += 1
        if attr.soft_sign_overcall_risk:
            overcall += 1

        if case.scaffold.density == "part_solid":
            part_solid_lean[baseline] += 1

        if case.gt_label:
            density_by_gt.setdefault(case.gt_label, Counter())
            density_by_gt[case.gt_label][case.scaffold.density] += 1
            fid = fidelity_vs_gt_rule(attr, case.gt_label)
            if fid.get("evaluated"):
                fidelity_n += 1
                if fid.get("baseline_matches_gt"):
                    fidelity_ok += 1
                else:
                    gt_vs_baseline[f"{case.gt_label}->{baseline}"] += 1
                    if len(disagreement_examples) < 15:
                        disagreement_examples.append(
                            {
                                "case_id": case.case_id,
                                "gt": case.gt_label,
                                "baseline": baseline,
                                "density": case.scaffold.density,
                                "soft_signs": list(case.scaffold.soft_signs),
                                "absences": list(case.scaffold.absences),
                                "overcall_risk": attr.soft_sign_overcall_risk,
                                "top_drivers": [
                                    d.to_dict() for d in attr.top_drivers[:3]
                                ],
                            }
                        )

        gate = _simulate_gate(attr, retriever)
        if attr.soft_sign_overcall_risk and gate["dropped"] > 0:
            gate_cases += 1
        gate_drop_total += gate["dropped"]
        gate_keep_total += gate["kept"]

    report = {
        "n_cases_with_scaffold": n,
        "soft_sign_overcall_risk": {
            "count": overcall,
            "rate": (overcall / n) if n else 0.0,
        },
        "explanation_fidelity": {
            "n": fidelity_n,
            "baseline_matches_gt": fidelity_ok,
            "rate": (fidelity_ok / fidelity_n) if fidelity_n else 0.0,
            "gt_vs_baseline_mismatches": dict(gt_vs_baseline),
        },
        "causal_baseline_counts": dict(baseline_counts),
        "part_solid_morphology_lean": dict(part_solid_lean),
        "density_by_gt": {k: dict(v) for k, v in density_by_gt.items()},
        "causal_gate_on_decision_axis_kb": {
            "cases_with_drops": gate_cases,
            "total_kept": gate_keep_total,
            "total_dropped": gate_drop_total,
            "note": (
                "Drops only fire when soft_sign_overcall_risk=True and a "
                "chunk pushes IAC without protective AIS/overcall language."
            ),
        },
        "disagreement_examples": disagreement_examples,
    }
    return report


def format_report(report: dict[str, Any]) -> str:
    lines = [
        "=" * 72,
        "  CAUSAL / CIExplainer OFFLINE REPORT",
        "=" * 72,
        f"Cases with scaffold : {report['n_cases_with_scaffold']}",
        (
            f"soft_sign_overcall  : "
            f"{report['soft_sign_overcall_risk']['count']}/"
            f"{report['n_cases_with_scaffold']} = "
            f"{report['soft_sign_overcall_risk']['rate']:.4f}"
        ),
        (
            f"Fidelity (baseline≡GT): "
            f"{report['explanation_fidelity']['baseline_matches_gt']}/"
            f"{report['explanation_fidelity']['n']} = "
            f"{report['explanation_fidelity']['rate']:.4f}"
        ),
        f"Causal baselines   : {report['causal_baseline_counts']}",
        f"Part-solid leans   : {report['part_solid_morphology_lean']}",
        "Density × GT:",
    ]
    for gt, dens in report["density_by_gt"].items():
        lines.append(f"  GT={gt}: {dens}")
    gate = report["causal_gate_on_decision_axis_kb"]
    lines.append(
        f"Gate drops (overcall cases): {gate['cases_with_drops']} cases; "
        f"kept={gate['total_kept']} dropped={gate['total_dropped']}"
    )
    mism = report["explanation_fidelity"]["gt_vs_baseline_mismatches"]
    if mism:
        lines.append(f"GT→baseline mismatches: {mism}")
    if report["disagreement_examples"]:
        lines.append("\nDisagreement examples (up to 15):")
        for ex in report["disagreement_examples"]:
            lines.append(
                f"  {ex['case_id']}: gt={ex['gt']} baseline={ex['baseline']} "
                f"density={ex['density']} soft={ex['soft_signs']} "
                f"overcall={ex['overcall_risk']}"
            )
    return "\n".join(lines)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--jsonl",
        default=str(root / "shenzhen_processed/lung_eval_split.jsonl"),
    )
    p.add_argument(
        "--images",
        default=str(root / "shenzhen_processed/images"),
    )
    p.add_argument(
        "--masks",
        default=str(root / "shenzhen_processed/masks"),
    )
    p.add_argument(
        "--gt",
        default=str(root / "shenzhen_processed/lung_class.xlsx"),
    )
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out-json", default=None)
    args = p.parse_args()

    ds = LungDataset(
        jsonl_path=args.jsonl,
        image_root=args.images,
        gt_xlsx_path=args.gt,
        mask_root=args.masks,
        use_scaffold=True,
        estimate_solid_from_mask=False,
    )
    cases = list(ds.iter_cases(limit=args.limit))
    report = evaluate(cases)
    print(format_report(report))

    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
