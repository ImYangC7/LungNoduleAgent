"""G2TeXPlainer-style natural-language rendering of causal subgraphs.

Takes a :class:`~lung_agents.causal_explainer.CausalAttribution` (the
analogue of CIExplainer's ``G_EXP``) and emits a short analytical
paragraph a non-expert can read — mirroring Caldas et al. G2TeXPlainer.

Default path is **template / rule-based** (no LLM, deterministic, cheap).
Optional ``async`` LLM polish uses a motivation-aware prompt (paper P4).
"""
from __future__ import annotations

from typing import Any

from lung_agents.causal_explainer import CausalAttribution, CausalEffect
from lung_agents.labels import LABEL_TO_LONG_EN
from lung_agents.scaffold import StructuredNoduleScaffold

# Motivation-aware system prompt (paper P4 analogue).
G2TEX_SYSTEM_PROMPT = """\
You are a clinical science writer. Convert the CAUSAL_DRIVERS block into
4-6 analytical English sentences that explain why the structured facts
support the stated diagnosis class.

Hard constraints:
  * ONLY cite fields listed under Top causal drivers / Strongest interventions.
  * If soft_sign_overcall_risk is True, explicitly say soft signs are
    insufficient to upgrade a pure ground-glass nodule to IAC.
  * Do NOT invent sizes (mm/cm), new imaging findings, or labels outside
    AIS / MIA / IAC.
  * Prefer causal language ("because density is …") over correlational
    hedging ("may be associated with …").
"""


def _label_phrase(label: str | None) -> str:
    if not label:
        return "an inconclusive class under the density-only rule table"
    long = LABEL_TO_LONG_EN.get(label, label)
    return f"{label} ({long})"


def _density_sentence(scaffold: StructuredNoduleScaffold, label: str | None) -> str:
    dens = scaffold.density
    if dens == "pure_ground_glass":
        suggested, rule = scaffold.suggested_rule()
        if rule.startswith("R1b"):
            return (
                "STRUCTURED_FACTS density is pure_ground_glass (solid absent) "
                "but ≥2 invasive soft signs trigger R1b, which leans "
                f"{_label_phrase(label or suggested or 'MIA')} rather than AIS; "
                "IAC remains disallowed without a solid component."
            )
        return (
            f"The controlling causal factor is density=pure_ground_glass "
            f"(solid component absent), which under rule R1 supports "
            f"{_label_phrase(label or 'AIS')}."
        )
    if dens == "solid":
        return (
            f"The controlling causal factor is density=solid, which under "
            f"rule R4 supports {_label_phrase(label or 'IAC')}."
        )
    if dens == "part_solid":
        if label in ("MIA", "IAC"):
            return (
                "The controlling causal factor is density=part_solid; the "
                f"R2 morphology lean (soft signs / absences, no mm) supports "
                f"{_label_phrase(label)}."
            )
        return (
            "The controlling causal factor is density=part_solid; without "
            "a clear morphology lean the rule table alone cannot separate "
            "MIA from IAC (rule R2 / part_solid_no_size_policy)."
        )
    return (
        "Density is unknown in STRUCTURED_FACTS, so the causal baseline "
        "is inconclusive and soft signs must not invent a class."
    )


def _top_density_flip(effects: list[CausalEffect]) -> CausalEffect | None:
    candidates = [
        e for e in effects if e.field == "density" and e.abs_tau > 0
    ]
    return max(candidates, key=lambda e: e.abs_tau) if candidates else None


def render_causal_narrative(
    scaffold: StructuredNoduleScaffold,
    attribution: CausalAttribution,
    *,
    commit_label: str | None = None,
) -> str:
    """Deterministic 4–6 sentence explanation (no LLM)."""
    label = commit_label or attribution.predicted_label or attribution.baseline_label
    sentences: list[str] = []

    sentences.append(_density_sentence(scaffold, attribution.baseline_label))

    flip = _top_density_flip(attribution.effects)
    if flip is not None:
        sentences.append(
            f"Counterfactual check: changing density to '{flip.intervention}' "
            f"moves the rule-based class from {flip.baseline_label or 'inconclusive'} "
            f"to {flip.counterfactual_label or 'inconclusive'} "
            f"(τ={flip.tau:+.1f} on the AIS<MIA<IAC severity scale), "
            f"confirming density as a high-|τ| causal driver."
        )

    if scaffold.soft_signs:
        signs = ", ".join(scaffold.soft_signs)
        if attribution.soft_sign_overcall_risk and attribution.baseline_label == "AIS":
            sentences.append(
                f"Soft signs present ({signs}) are correlational only here: "
                f"clearing them leaves the rule label unchanged, so they must "
                f"not upgrade pure ground-glass to IAC."
            )
        elif attribution.baseline_label == "MIA" and scaffold.density == "pure_ground_glass":
            sentences.append(
                f"Soft signs ({signs}) drive the R1b AIS→MIA lean on this pure "
                f"GGN; they still must not escalate to IAC without solid component."
            )
        else:
            sentences.append(
                f"Soft signs ({signs}) are supporting features that may adjust "
                f"confidence within a class but do not outrank density."
            )

    if scaffold.absences:
        sentences.append(
            "Absence findings ("
            + ", ".join(scaffold.absences)
            + ") count as positive evidence under Stage-III policy and "
            "should be weighed alongside density, not ignored as missing data."
        )

    if (
        label
        and attribution.baseline_label
        and label != attribution.baseline_label
    ):
        sentences.append(
            f"The committed judgement is {label}, which differs from the "
            f"rule baseline {attribution.baseline_label}; any override must "
            f"cite image-grounded solid-component evidence without inventing "
            f"millimetre sizes."
        )
    elif label:
        sentences.append(
            f"Overall, the causal subgraph supports {_label_phrase(label)} "
            f"as the explanation-faithful reading of STRUCTURED_FACTS."
        )

    # Keep roughly 4–6 sentences as in the paper.
    return " ".join(sentences[:6])


async def render_causal_narrative_llm(
    model: Any,
    scaffold: StructuredNoduleScaffold,
    attribution: CausalAttribution,
    *,
    commit_label: str | None = None,
) -> str:
    """Optional LLM polish (motivation-aware P4-style prompt)."""
    template = render_causal_narrative(
        scaffold, attribution, commit_label=commit_label
    )
    user = "\n".join(
        [
            attribution.to_prompt_block(),
            "",
            "## Draft narrative (may edit for clarity, keep facts)",
            template,
            "",
            f"Committed label hint: {commit_label or attribution.predicted_label or 'n/a'}",
        ]
    )
    response = await model.call(
        user_prompt=user,
        system_prompt=G2TEX_SYSTEM_PROMPT,
    )
    return (response.content or "").strip() or template
