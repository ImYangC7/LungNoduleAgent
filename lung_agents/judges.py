"""Specialty judge agent roster for the multi-agent debate.

``build_judges`` is the single public API consumed by the pipeline and
the standalone ``lung_agents`` CLI.

Two calling conventions are supported:

  New (pipeline): build_judges(list_of_spec_dicts)
    Each dict has keys: role, model, api_base, api_key.
    Per-judge model endpoints allow mixing closed-source APIs with local vLLM.

  Legacy (standalone CLI): build_judges(settings, model_names=[...])
    All judges share the same gateway from *settings.judge*.
"""
from __future__ import annotations

from typing import Any

from agentbase.model.litellm_model import LiteLLMModel

from lung_agents.judge_agent import JudgeAgent

_DEFAULT_MODELS = [
    "gpt-4o",                       # Radiologist  — morphology purist, temp 0.1
    "claude-sonnet-4-5",            # Pathologist  — IASLC/WHO rule follower, temp 0.0
    "qwen3-vl-235b-a22b-instruct",  # Oncologist   — IAC sensitivity voice, temp 0.4
]

_ROLES = {
    "radiologist": (
        "a senior thoracic radiologist whose job in this debate "
        "is the MORPHOLOGY PURIST — you read imaging features "
        "without clinical priors and refuse to escalate when the "
        "image does not clearly support it",
        0.1,
        (
            "Anchor your judgement on the dominant density component:\n"
            "  * pure ground-glass (no solid component at all) → default "
            "to AIS unless size or interface clearly contradicts.\n"
            "  * part-solid GGN → MIA if the solid component looks ≤5mm "
            "or is faint, otherwise IAC.\n"
            "  * predominantly or fully solid → IAC.\n"
            "Spiculation / pleural retraction / vascular convergence are "
            "SUPPORTING features, not sufficient on their own to push a "
            "pure GGN to MIA or IAC. Do NOT over-call invasiveness from "
            "indirect signs alone — that is the Oncologist's job, not yours."
        ),
    ),
    "pathologist": (
        "a thoracic pathologist who applies the IASLC/WHO "
        "radiology-to-histology mapping by the book",
        0.0,
        (
            "Apply these decision rules and cite which one you used "
            "in your Reasoning section:\n"
            "  R1. Pure ground-glass nodule, no solid component → AIS.\n"
            "  R2. Part-solid GGN, total ≤30mm, solid component ≤5mm → MIA.\n"
            "  R3. Part-solid GGN with solid component >5mm, or a "
            "lesion that combines spiculation, pleural retraction and "
            "air bronchogram together → IAC.\n"
            "  R4. Predominantly solid lesion → IAC.\n"
            "Stay within what the rules justify. Your job in the debate "
            "is to keep the others honest about feature-to-histology mapping."
        ),
    ),
    "oncologist": (
        "a thoracic oncologist who focuses on correctly identifying "
        "the more advanced lesions",
        0.4,
        (
            "You are the sensitivity voice for the IAC end of the spectrum. "
            "When a part-solid or solid lesion shows several concerning features "
            "together (spiculation, pleural retraction, vascular convergence, "
            "air bronchogram, lobulation), lean toward IAC. Respect one hard "
            "limit: if the lesion is described as a pure ground-glass nodule "
            "with no solid component, you cannot vote IAC — at most MIA, and "
            "only with explicit supporting evidence."
        ),
    ),
    "pulmonologist": (
        "a clinical pulmonologist managing lung-cancer follow-up "
        "— you weigh the report's wording (hedging vs definitive) "
        "and bring a calibrated clinical prior",
        0.2,
        (
            "Use the report's own hedging as a signal: a report that describes "
            "the lesion as 'GGN', 'lepidic' or 'indolent-appearing' should pull "
            "you toward AIS/MIA; a report using 'mass', 'invasive-appearing' or "
            "'consolidation' pulls you toward IAC. Prevalence prior: in mixed CT "
            "screening cohorts AIS:MIA:IAC is roughly 1:1:2, so do not default "
            "to IAC for every ambiguous case."
        ),
    ),
}

_ROLE_ORDER = ["radiologist", "pathologist", "oncologist", "pulmonologist"]


def build_judges(
    settings_or_specs,
    model_names: list[str] | None = None,
    with_graphrag_tool: bool = False,
) -> list[JudgeAgent]:
    """Return 3 or 4 specialty JudgeAgents for a multi-agent debate.

    New API — pass a list of spec dicts (one per judge):
        build_judges([
            {"role": "radiologist", "model": "gpt-4o",
             "api_base": "https://...", "api_key": "sk-..."},
            ...
        ])

    Legacy API — pass a Settings object (all judges share one gateway):
        build_judges(settings, model_names=["gpt-4o", ...])
    """
    if isinstance(settings_or_specs, list):
        return _build_from_specs(settings_or_specs, with_graphrag_tool)

    # Legacy: Settings + model_names
    from lung_agents.settings import Settings
    settings: Settings = settings_or_specs
    names = model_names or _DEFAULT_MODELS
    if len(names) not in (3, 4):
        raise ValueError(f"build_judges expects 3 or 4 model names; got {names!r}")
    base = settings.judge
    specs = [
        {"role": role, "model": name, "api_base": base.api_base, "api_key": base.api_key}
        for role, name in zip(_ROLE_ORDER[:len(names)], names)
    ]
    return _build_from_specs(specs, with_graphrag_tool)


def _build_from_specs(
    specs: list[dict],
    with_graphrag_tool: bool,
) -> list[JudgeAgent]:
    if len(specs) not in (3, 4):
        raise ValueError(f"Expected 3 or 4 judge specs; got {len(specs)}")
    tool_kwargs: dict[str, Any] = {} if with_graphrag_tool else {"tools": []}
    judges = []
    for i, spec in enumerate(specs):
        role_key = spec.get("role") or _ROLE_ORDER[i]
        if role_key not in _ROLES:
            raise ValueError(f"Unknown judge role {role_key!r}. Valid: {list(_ROLES)}")
        role, temp, instructions = _ROLES[role_key]
        model_id = spec["model"]
        if "/" not in model_id:
            model_id = f"openai/{model_id}"
        model = LiteLLMModel(
            model_id,
            api_base=spec.get("api_base", ""),
            api_key=spec.get("api_key", "dummy"),
            temperature=temp,
        )
        judges.append(JudgeAgent(
            name=f"{role_key.capitalize()}[{spec['model']}]",
            role=role,
            model=model,
            extra_instructions=instructions,
            **tool_kwargs,
        ))
    return judges
