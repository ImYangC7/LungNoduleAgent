"""Run the lung-nodule multi-agent debate over the Shenzhen dataset.

Usage:
    cd /home/gyf/yc/lnagent
    python -m lung_agents.main --limit 20 --max-rounds 3 --verbose

The script:
  * loads cases from simulated_radiologist/training/lung_train.jsonl + lung_class.xlsx
  * spins up four specialty judge agents + one summary agent
  * runs the debate per case (parallelism is internal to one case)
  * writes per-case JSON traces to ./lung_agents_runs/<run_name>/
  * prints overall + per-class accuracy at the end
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Allow running without `pip install -e EasyAgent`
_THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS.parent / "EasyAgent"))

from easyagent.model.litellm_model import LiteLLMModel  # noqa: E402
from easyagent.model.schema import Message  # noqa: E402

from lung_agents.causal_explainer import (  # noqa: E402
    attribute_scaffold,
    fidelity_vs_gt_rule,
)
from lung_agents.conversation import (  # noqa: E402
    AgentResponse,
    ConversationStore,
    RoundRecord,
)
from lung_agents.dataset import LungCase, LungDataset  # noqa: E402
from lung_agents.g2texplainer import render_causal_narrative  # noqa: E402
from lung_agents.graphrag.config import (  # noqa: E402
    reset_case_causal,
    set_case_causal,
)
from lung_agents.labels import (  # noqa: E402
    ALL_LABELS,
    extract_label_from_response,
)
from lung_agents.graphrag import configure_retriever  # noqa: E402
from lung_agents.graphrag.config import info as graphrag_info  # noqa: E402
from lung_agents.graphrag.decision_axis_kb import (  # noqa: E402
    CompositeRetriever,
    DecisionAxisRetriever,
)
from lung_agents.graphrag.index_builder import (  # noqa: E402
    load_retriever_from_index,
)
from lung_agents.judge_agent import JudgeAgent  # noqa: E402
from lung_agents.orchestrator import DebateOrchestrator, DebateResult  # noqa: E402
from lung_agents.scaffold_eval import (  # noqa: E402
    ScaffoldEvalStats,
    accumulate_scaffold_eval,
)
from lung_agents.settings import ModelSpec, Settings  # noqa: E402
from lung_agents.summary_agent import SummaryAgent  # noqa: E402

# ── Default paths ──────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JSONL = ROOT / "shenzhen_processed/lung_eval_split_with_size.jsonl"
DEFAULT_IMAGES = ROOT / "shenzhen_processed/images"
DEFAULT_MASKS = ROOT / "shenzhen_processed/masks"
DEFAULT_GT = ROOT / "shenzhen_processed/lung_class.xlsx"


# ── Judge agent roster ────────────────────────────────────────────────

def build_judges(
    settings: Settings,
    model_names: list[str] | None = None,
    with_graphrag_tool: bool = True,
    rag_only: bool = False,
) -> list[JudgeAgent]:
    """Three specialty agents — heterogeneous-model edition.

    Half-majority threshold = 2 (out of 3). Every judge keeps its own
    differentiated specialty prompt + temperature, but now also runs on
    a DIFFERENT underlying multimodal LLM so the round-1 priors are not
    just prompt-induced but also model-induced.

    ``model_names`` is a 3-element list of model ids to bind, in order:
      [Radiologist, Pathologist, Oncologist]
    Each id is routed through ``settings.judge`` (same gateway / key),
    only the model field is overridden. Defaults to a confirmed-working
    cross-vendor lineup on the deepwisdom gateway.

    When ``rag_only=True``, judges get report + image + GraphRAG only
    (no STRUCTURED_FACTS / Stage-I / hand-rule prompt content).
    """
    if not model_names:
        model_names = [
            "qwen3.7-flash-2026-07-15",  # Radiologist
            "qwen3.7-plus",             # Pathologist
            "qwen3.7-plus-2026-05-26",  # Oncologist
        ]
    if len(model_names) not in (3, 4):
        raise ValueError(
            f"build_judges expects 3 or 4 model names; got {model_names!r}"
        )

    base = settings.judge

    def _new_model(model_id: str, temperature: float) -> LiteLLMModel:
        # Same gateway / key as the default judge spec, only the model
        # name is swapped per judge.
        spec = ModelSpec(
            api_base=base.api_base,
            api_key=base.api_key,
            model=model_id,
        )
        return spec.litellm_model(temperature=temperature)

    # Unpack: 3-judge mode (Radiologist, Pathologist, Oncologist) or
    # 4-judge mode (… plus Pulmonologist as the 4th, mainly used to
    # replicate the EXP2 historical config).
    radiologist_model = model_names[0]
    pathologist_model = model_names[1]
    oncologist_model = model_names[2]
    pulmonologist_model = model_names[3] if len(model_names) == 4 else None

    # When the GraphRAG backend is null, hide the tool entirely. Otherwise
    # every judge wastes one turn calling graphrag_search just to learn the
    # KB is unconfigured — and that empty-content + tool_call assistant
    # message is exactly what trips Bedrock-routed Claude.
    common_kwargs: dict[str, Any] = {"rag_only": rag_only}
    if not with_graphrag_tool:
        common_kwargs["tools"] = []

    if rag_only:
        rad_extra = (
            "Use the report, the CT image, and graphrag_search. "
            "Discriminate AIS / MIA / IAC — do not collapse to one class."
        )
        path_extra = (
            "Map radiology findings to histology using the report, image, "
            "and GraphRAG evidence. Discriminate all three classes."
        )
        onc_extra = (
            "Focus on correctly identifying more advanced lesions when the "
            "report/image/RAG support it. Discriminate all three classes."
        )
        pulm_extra = (
            "Weigh the report wording and GraphRAG evidence; discriminate "
            "AIS / MIA / IAC."
        )
    else:
        rad_extra = (
            "Anchor on STRUCTURED_FACTS + the Stage-I classifier prior "
            "(when shown). The prior is calibrated on train — keep it "
            "unless the image clearly contradicts it.\n"
            "Read density / solid presence / soft signs as imaging "
            "context, not as hard decision rules. Soft signs alone must "
            "never force IAC on pure_ground_glass.\n"
            "SIZE POLICY: use long/short diameter from STRUCTURED_FACTS "
            "when present; never invent mm/cm.\n"
            "Discriminate AIS / MIA / IAC — do not collapse to one class."
        )
        path_extra = (
            "Map radiology findings to histology using STRUCTURED_FACTS "
            "and the Stage-I classifier prior (when present) as the "
            "default starting point. Override the prior only with clear "
            "image evidence "
            "(visible solid core, frank invasive morphology) — never "
            "because of a memorised density rule table.\n"
            "In Drivers cite STRUCTURED_FACTS fields (density, soft_signs, "
            "stage1 prior when present), not R1/R2/R4 labels.\n"
            "SIZE POLICY: use STRUCTURED_FACTS diameters when present; "
            "never invent millimetre sizes. Soft signs never "
            "upgrade pure_ground_glass to IAC. Discriminate all three "
            "classes."
        )
        onc_extra = (
            "You are the sensitivity voice for the IAC end of the "
            "spectrum. SIZE POLICY: use STRUCTURED_FACTS diameters when "
            "present; never invent millimetre "
            "sizes. Prefer the Stage-I prior when present unless the image shows a "
            "clear solid core or frank invasive morphology the scaffold "
            "under-called. Never escalate pure_ground_glass to IAC on "
            "soft signs alone. You may respectfully disagree with other "
            "judges when imaging supports a higher-grade reading."
        )
        pulm_extra = (
            "Use the report's own hedging as a signal: a report "
            "that describes the lesion as 'GGN', 'lepidic' or "
            "'indolent-appearing' should pull you toward AIS/MIA; "
            "a report using 'mass', 'invasive-appearing' or "
            "'consolidation' pulls you toward IAC. Prevalence "
            "prior: in mixed CT screening cohorts AIS:MIA:IAC is "
            "roughly 1:1:2, so do not default to IAC for every "
            "ambiguous case. Be the calibrated voice."
        )

    judges: list[JudgeAgent] = [
        JudgeAgent(
            name=f"Radiologist[{radiologist_model}]",
            role=(
                "a senior thoracic radiologist whose job in this debate "
                "is the MORPHOLOGY PURIST — you read imaging features "
                "without clinical priors and refuse to escalate when the "
                "image does not clearly support it"
            ),
            model=_new_model(radiologist_model, temperature=0.1),
            extra_instructions=rad_extra,
            **common_kwargs,
        ),
        JudgeAgent(
            name=f"Pathologist[{pathologist_model}]",
            role=(
                "a thoracic pathologist who applies the IASLC/WHO "
                "radiology-to-histology mapping by the book"
            ),
            model=_new_model(pathologist_model, temperature=0.0),
            extra_instructions=path_extra,
            **common_kwargs,
        ),
        JudgeAgent(
            name=f"Oncologist[{oncologist_model}]",
            role=(
                "a thoracic oncologist who focuses on correctly identifying "
                "the more advanced lesions"
            ),
            model=_new_model(oncologist_model, temperature=0.4),
            extra_instructions=onc_extra,
            **common_kwargs,
        ),
    ]

    # 4-judge mode: add Pulmonologist (used to replicate the historical
    # EXP2 lineup, which had four specialty judges with the same gpt-4o
    # underneath). Half-majority threshold then becomes 2/4 instead of
    # 2/3, and the prevalence-prior voice is added back.
    if pulmonologist_model is not None:
        judges.append(
            JudgeAgent(
                name=f"Pulmonologist[{pulmonologist_model}]",
                role=(
                    "a clinical pulmonologist managing lung-cancer follow-up "
                    "— you weigh the report's wording (hedging vs definitive) "
                    "and bring a calibrated clinical prior"
                ),
                model=_new_model(pulmonologist_model, temperature=0.2),
                extra_instructions=pulm_extra,
                **common_kwargs,
            )
        )

    return judges


# ── Single-LLM baseline ───────────────────────────────────────────────

SINGLE_SYSTEM_PROMPT = """\
You are a senior thoracic radiologist. Classify the lung nodule shown in
the attached chest CT crop into exactly one of three malignancy classes:

  * AIS — adenocarcinoma in situ (pure ground-glass, solid component absent)
  * MIA — minimally invasive adenocarcinoma (part-solid, indolent morphology)
  * IAC — invasive adenocarcinoma (solid, or part-solid with frank invasive
          morphology)

SIZE POLICY: Use diameters listed in STRUCTURED_FACTS when present.
Do NOT invent or estimate numeric sizes that are not listed.

Decision aid (STRUCTURED_FACTS override free-text wording when present):
  * Prefer the Stage-I classifier prior when shown; revise only if the
    image clearly contradicts it.
  * Soft signs must not force IAC on pure_ground_glass.
  * Do NOT apply memorised R1/R2/R4 rule tables.

Respond with a brief 2-4 sentence reasoning, then a Drivers block citing
STRUCTURED_FACTS fields when available, then end with EXACTLY this final
line (and nothing after it):

Drivers:
  - field: <name>, value: <value>, note: <brief reason>
JUDGEMENT: <AIS|MIA|IAC>
"""


async def run_single_case(
    case: LungCase,
    model: LiteLLMModel,
    *,
    causal_explain: bool = True,
    causal_top_l: int = 5,
    causal_n_samples: int = 10,
) -> DebateResult:
    """One direct LLM call per case (no debate, no tools, no rounds).

    Returns a :class:`DebateResult` with the same shape as the MAS path
    so the surrounding tally / trace code does not need to branch.
    """
    content = JudgeAgent._build_multimodal_content(
        case.report, case.image_path, scaffold=case.scaffold
    )
    msgs = [
        Message.system(SINGLE_SYSTEM_PROMPT),
        Message.user(content),
    ]
    response = await model.call_with_history(msgs)
    text = response.content or ""
    label = extract_label_from_response(text)

    # Wrap into the same DebateResult shape so the rest of the pipeline
    # is mode-agnostic.
    convo = ConversationStore(case_id=case.case_id)
    convo.add_round(
        RoundRecord(
            round_num=1,
            responses=[
                AgentResponse(
                    agent_name="SingleGPT4o",
                    role="single-LLM baseline",
                    content=text,
                    judgement=label,
                )
            ],
            summary="",
        )
    )
    convo.final_label = label
    convo.consensus_round = 1 if label else None
    result = DebateResult(
        case_id=case.case_id,
        gt_label=case.gt_label,
        predicted_label=label,
        consensus_round=1 if label else None,
        rounds_taken=1,
        conversation=convo,
    )
    if causal_explain and case.scaffold is not None:
        attr = attribute_scaffold(
            case.scaffold,
            predicted_label=label,
            top_l=causal_top_l,
            n_samples=causal_n_samples,
        )
        result.causal_attribution = attr
        result.causal_narrative = render_causal_narrative(
            case.scaffold, attr, commit_label=label
        )
    return result


async def run_single_case_with_gate(
    case: LungCase,
    model: LiteLLMModel,
    *,
    causal_explain: bool = True,
    causal_top_l: int = 5,
    causal_n_samples: int = 10,
) -> DebateResult:
    """Bind case causal ContextVar around :func:`run_single_case`."""
    token = None
    if causal_explain and case.scaffold is not None:
        token = set_case_causal(
            attribute_scaffold(
                case.scaffold,
                top_l=causal_top_l,
                n_samples=causal_n_samples,
            )
        )
    try:
        return await run_single_case(
            case,
            model,
            causal_explain=causal_explain,
            causal_top_l=causal_top_l,
            causal_n_samples=causal_n_samples,
        )
    finally:
        reset_case_causal(token)


# ── Runner ────────────────────────────────────────────────────────────

async def run_dataset(args: argparse.Namespace) -> None:
    settings = Settings.load(args.config)
    print(settings.describe())
    print()

    # --rag-only keeps bare prompts; extras stay off unless separately enabled.
    if getattr(args, "rag_only", False):
        args.use_scaffold = False
        args.causal_explain = False
        args.stage1_prior = False
        args.decision_axis_kb = False

    # Resolve relative paths against the *launch* cwd BEFORE GraphRAG loads.
    # microsoft graphrag.config.load_config() silently chdirs into the
    # workspace, so a later Path(out_dir).resolve() would land under
    # ${graphrag_workspace}/lung_agents_runs/ instead of repo-root
    # lung_agents_runs/.
    launch_cwd = Path.cwd()
    args.jsonl = str(Path(args.jsonl).expanduser().resolve())
    args.images = str(Path(args.images).expanduser().resolve())
    args.masks = str(Path(args.masks).expanduser().resolve()) if args.masks else args.masks
    args.gt = str(Path(args.gt).expanduser().resolve())
    args.out_dir = str(Path(args.out_dir).expanduser().resolve())
    if args.graphrag_workspace:
        args.graphrag_workspace = str(
            Path(args.graphrag_workspace).expanduser().resolve()
        )
    print(f"Launch cwd : {launch_cwd}")
    print(f"Out dir    : {args.out_dir}")

    dataset = LungDataset(
        jsonl_path=args.jsonl,
        image_root=args.images,
        gt_xlsx_path=args.gt,
        mask_root=args.masks,
        use_scaffold=args.use_scaffold,
        estimate_solid_from_mask=args.scaffold_solid_from_mask,
        include_size=args.include_size,
        use_stage1_classifier_prior=bool(
            args.use_scaffold and getattr(args, "stage1_prior", False)
        ),
    )
    print(f"GT cases loaded: {dataset.gt_size}")
    print(
        f"Scaffold    : "
        f"{'ON' if args.use_scaffold else 'OFF'}"
        f"  stage1_prior="
        f"{'ON' if getattr(args, 'stage1_prior', False) else 'OFF'}"
        f"  solid_from_mask="
        f"{'ON' if args.scaffold_solid_from_mask else 'OFF'}"
        f"  include_size={'ON' if args.include_size else 'OFF'}"
    )
    bare_prompts = (not args.use_scaffold) or getattr(args, "rag_only", False)
    if bare_prompts:
        print("Judge prompts: bare (report + image [+ GraphRAG if enabled])")
    print(
        f"Causal explain: "
        f"{'ON' if args.causal_explain else 'OFF'}  "
        f"(top_l={args.causal_top_l}, B={args.causal_n_samples})"
    )

    # Pick a GraphRAG backend. Three modes:
    #   * msft       — official Microsoft GraphRAG workspace (recommended)
    #   * embedding  — local embedding KNN baseline (no LLM at index time)
    #   * null       — no external KB
    # Always wrap with DecisionAxisRetriever (RIDE organ/axis-level analog)
    # so judges get balanced rule+counter-rule chunks even when the primary
    # backend is null or biased toward positive IAC findings.
    backend = (args.graphrag_backend or "null").lower()
    primary = None
    if backend == "msft":
        if not args.graphrag_workspace:
            raise SystemExit(
                "--graphrag-backend msft requires --graphrag-workspace "
                "pointing at the indexed graphrag root (with settings.yaml)."
            )
        settings.export_graphrag_env()
        settings.write_graphrag_dotenv(args.graphrag_workspace)
        from lung_agents.graphrag import _load_msgraphrag

        primary = _load_msgraphrag(
            args.graphrag_workspace,
            default_search=args.graphrag_search,
            community_level=args.graphrag_community_level,
        )
        print(f"GraphRAG (msft) loaded from {args.graphrag_workspace}")
    elif backend == "embedding":
        if not args.graphrag_index:
            raise SystemExit(
                "--graphrag-backend embedding requires --graphrag-index "
                "pointing at a chunks.jsonl directory."
            )
        primary = load_retriever_from_index(
            args.graphrag_index,
            embedding_model=settings.graphrag_embedding.model,
        )
        print(f"GraphRAG (embedding) loaded from {args.graphrag_index}")

    if args.decision_axis_kb:
        retriever = CompositeRetriever(
            primary=primary,
            axis_kb=DecisionAxisRetriever(),
            axis_slots=4,
        )
        configure_retriever(retriever)
        print(
            "Decision-axis KB: ON (per-axis RAG queries for "
            f"density/solid_presence/soft/absence; "
            f"primary={getattr(primary, 'name', None) or 'none'})"
        )
    elif primary is not None:
        configure_retriever(primary)
        print("Decision-axis KB: OFF")
    else:
        print("Decision-axis KB: OFF (no external GraphRAG either)")
    print(f"GraphRAG status   : {graphrag_info()}")

    # Enable the search tool when any knowledge source is live (external
    # GraphRAG and/or the built-in decision-axis KB).
    with_graphrag_tool = (
        args.graphrag_backend != "null" or args.decision_axis_kb
    )

    # ── Mode dispatch ───────────────────────────────────────────────
    # mas    : full multi-agent debate (4 differentiated judges)
    # single : one direct gpt-4o call per case (baseline)
    mode = args.mode
    if mode == "mas":
        judge_models = (
            [m.strip() for m in args.judge_models.split(",")]
            if args.judge_models
            else None
        )

        def build_orchestrator() -> DebateOrchestrator:
            # Summary agent only needed in 'summary' debate style; build
            # it lazily so 'cross' mode pays no extra setup cost.
            sa = (
                SummaryAgent(
                    settings.summary.litellm_model(),
                    rag_only=bare_prompts,
                )
                if args.debate_style == "summary"
                else None
            )
            return DebateOrchestrator(
                judges=build_judges(
                    settings,
                    model_names=judge_models,
                    with_graphrag_tool=with_graphrag_tool,
                    rag_only=bare_prompts,
                ),
                summary_agent=sa,
                max_rounds=args.max_rounds,
                verbose=args.verbose,
                debate_style=args.debate_style,
                early_stop=args.early_stop,
                serial_judges=args.serial_judges,
                request_interval=args.request_interval,
                causal_explain=args.causal_explain,
                causal_top_l=args.causal_top_l,
                causal_n_samples=args.causal_n_samples,
            )
        _probe = build_orchestrator()
        print(
            f"Mode     : MAS  ({len(_probe.judges)} judges, "
            f"style={args.debate_style}, "
            f"early_stop={args.early_stop}, "
            f"max_rounds={args.max_rounds}, "
            f"threshold={_probe.threshold})"
        )
        print(f"Roster   : {', '.join(j.name for j in _probe.judges)}")
        n_judges = len(_probe.judges)
    elif mode == "single":
        # One shared model instance — LiteLLMModel is just config.
        single_model = settings.judge.litellm_model(temperature=0.1)
        print(f"Mode     : SINGLE-GPT  (model={settings.judge.model})")
        n_judges = 1
    else:
        raise SystemExit(f"unknown --mode {mode!r}")

    print(f"Concurrency: {args.concurrency} cases in parallel")
    if mode == "mas" and args.serial_judges:
        print(
            "Judge requests: serial"
            f" (interval={args.request_interval:.1f}s)"
        )

    # out_dir already absolute (resolved at top of run_dataset).
    run_dir = Path(args.out_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Writing traces to: {run_dir}")

    total = 0
    correct = 0
    by_class_total: Counter = Counter()
    by_class_correct: Counter = Counter()
    confusion: dict[str, Counter] = defaultdict(Counter)
    no_consensus = 0
    scaffold_stats = ScaffoldEvalStats()
    t_start = time.time()

    cases = list(dataset.iter_cases(limit=args.limit))
    print(f"Cases to run: {len(cases)}")
    # Offline scaffold quality report (no LLM).
    # Only when scaffold + label prior are both enabled.
    label_prior_enabled = bool(getattr(args, "stage1_prior", False))
    if args.use_scaffold and label_prior_enabled:
        for c in cases:
            accumulate_scaffold_eval(
                scaffold_stats, c.scaffold, c.gt_label
            )
        if scaffold_stats.n:
            print(scaffold_stats.format_report())
            print()

    sem = asyncio.Semaphore(max(1, args.concurrency))

    async def run_one(case):
        async with sem:
            if mode == "mas":
                orch = build_orchestrator()
                return case, await orch.run(case)
            else:
                return case, await run_single_case_with_gate(
                    case,
                    single_model,
                    causal_explain=args.causal_explain,
                    causal_top_l=args.causal_top_l,
                    causal_n_samples=args.causal_n_samples,
                )

    tasks = [asyncio.create_task(run_one(c)) for c in cases]

    for fut in asyncio.as_completed(tasks):
        try:
            case, result = await fut
        except Exception as e:
            print(f"  !! case failed: {e}")
            continue
        total += 1

        # Persist trace
        scaffold_dict = (
            case.scaffold.to_dict() if case.scaffold is not None else None
        )
        drivers = (
            [d.to_dict() for d in case.scaffold.drivers_for(result.predicted_label)]
            if case.scaffold is not None
            else []
        )
        causal_drivers = (
            [d.to_dict() for d in result.causal_attribution.top_drivers]
            if result.causal_attribution is not None
            else []
        )
        # Prefer CIExplainer drivers in the trace when available.
        if causal_drivers:
            drivers = causal_drivers
        suggested = None
        suggested_rule = None
        if case.scaffold is not None:
            suggested, suggested_rule = case.scaffold.suggested_rule()
        fidelity = (
            fidelity_vs_gt_rule(result.causal_attribution, result.gt_label)
            if result.causal_attribution is not None
            else {"evaluated": False}
        )
        trace = {
            "case_id": result.case_id,
            "gt_label": result.gt_label,
            "predicted_label": result.predicted_label,
            "scaffold_suggested_label": suggested,
            "scaffold_suggested_rule": suggested_rule,
            "scaffold": scaffold_dict,
            "decision_drivers": drivers,
            "causal_attribution": (
                result.causal_attribution.to_dict()
                if result.causal_attribution is not None
                else None
            ),
            "causal_narrative": result.causal_narrative,
            "explanation_fidelity": fidelity,
            "consensus_round": result.consensus_round,
            "rounds_taken": result.rounds_taken,
            "rounds": [
                {
                    "round_num": r.round_num,
                    "responses": [
                        {
                            "agent_name": resp.agent_name,
                            "role": resp.role,
                            "judgement": resp.judgement,
                            "content": resp.content,
                        }
                        for resp in r.responses
                    ],
                    "summary": r.summary,
                }
                for r in result.conversation.rounds
            ],
        }
        (run_dir / f"{case.case_id}.json").write_text(
            json.dumps(trace, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # Tally
        if result.consensus_round is None:
            no_consensus += 1
        if result.gt_label is not None:
            by_class_total[result.gt_label] += 1
            confusion[result.gt_label][result.predicted_label or "NONE"] += 1
            if result.is_correct():
                correct += 1
                by_class_correct[result.gt_label] += 1

        # Live progress line
        acc = correct / total if total else 0.0
        elapsed = time.time() - t_start
        print(
            f"[{total}] {case.case_id} GT={result.gt_label} "
            f"PRED={result.predicted_label} round={result.rounds_taken} | "
            f"running acc={acc:.3f} ({correct}/{total})  elapsed={elapsed:.0f}s"
        )

    # ── Final report ──────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("  FINAL REPORT")
    print("=" * 72)
    print(f"Cases run         : {total}")
    print(f"No-consensus runs : {no_consensus}")
    if total:
        print(f"Overall accuracy  : {correct}/{total} = {correct/total:.4f}")
    for label in ALL_LABELS:
        n = by_class_total[label]
        c = by_class_correct[label]
        if n:
            print(f"  {label}: {c}/{n} = {c/n:.4f}")
    print("\nConfusion matrix (rows=GT, cols=PRED):")
    header = "        " + " ".join(f"{l:>5}" for l in (*ALL_LABELS, "NONE"))
    print(header)
    for gt in ALL_LABELS:
        row = " ".join(f"{confusion[gt].get(p, 0):>5}" for p in (*ALL_LABELS, "NONE"))
        print(f"  {gt:<5} {row}")

    summary_path = run_dir / "_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "total": total,
                "correct": correct,
                "no_consensus": no_consensus,
                "by_class_total": dict(by_class_total),
                "by_class_correct": dict(by_class_correct),
                "confusion": {k: dict(v) for k, v in confusion.items()},
                "judge_model": settings.judge.model,
                "summary_model": settings.summary.model,
                "graphrag_llm": settings.graphrag_llm.model,
                "graphrag_embed": settings.graphrag_embedding.model,
                "max_rounds": args.max_rounds,
                "n_judges": n_judges,
                "mode": mode,
                "concurrency": args.concurrency,
                "use_scaffold": args.use_scaffold,
                "include_size": args.include_size,
                "scaffold_solid_from_mask": args.scaffold_solid_from_mask,
                "stage1_prior": getattr(args, "stage1_prior", False),
                "decision_axis_kb": args.decision_axis_kb,
                "causal_explain": args.causal_explain,
                "graphrag_backend": args.graphrag_backend,
                "causal_top_l": args.causal_top_l,
                "causal_n_samples": args.causal_n_samples,
                "scaffold_eval": scaffold_stats.to_dict(),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSummary saved to: {summary_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--jsonl", default=str(DEFAULT_JSONL))
    p.add_argument("--images", default=str(DEFAULT_IMAGES))
    p.add_argument("--masks", default=str(DEFAULT_MASKS))
    p.add_argument("--gt", default=str(DEFAULT_GT))
    p.add_argument(
        "--use-scaffold",
        dest="use_scaffold",
        action="store_true",
        default=False,
        help="Inject STRUCTURED_FACTS into judge/single prompts (default OFF).",
    )
    p.add_argument(
        "--no-scaffold",
        dest="use_scaffold",
        action="store_false",
        help="Disable STRUCTURED_FACTS (default).",
    )
    p.add_argument(
        "--include-size",
        dest="include_size",
        action="store_true",
        default=True,
        help="Keep long/short diameter in report + scaffold (default ON). "
             "Use *_with_size.jsonl or DAM outputs with size fields.",
    )
    p.add_argument(
        "--no-include-size",
        dest="include_size",
        action="store_false",
        help="Strip numeric size from captions / scaffold (ablation).",
    )
    p.add_argument(
        "--scaffold-solid-from-mask",
        dest="scaffold_solid_from_mask",
        action="store_true",
        default=False,
        help="Estimate solid_component_mm from mask bright-core "
             "(needs --include-size; default OFF).",
    )
    p.add_argument(
        "--no-scaffold-solid-from-mask",
        dest="scaffold_solid_from_mask",
        action="store_false",
        help="Disable mask-based solid-component estimate (default).",
    )
    p.add_argument(
        "--stage1-prior",
        dest="stage1_prior",
        action="store_true",
        default=False,
        help="Enable Stage-I classifier / R1–R4 suggested label prior in "
             "STRUCTURED_FACTS (default OFF; requires --use-scaffold).",
    )
    p.add_argument(
        "--no-stage1-prior",
        dest="stage1_prior",
        action="store_false",
        help="Disable Stage-I / rule label prior (default).",
    )
    p.add_argument(
        "--rag-only",
        dest="rag_only",
        action="store_true",
        default=False,
        help="Force bare judge prompts (report+image[+GraphRAG]). "
             "Now largely the default when --use-scaffold is off.",
    )
    p.add_argument(
        "--decision-axis-kb",
        dest="decision_axis_kb",
        action="store_true",
        default=False,
        help="Enable built-in R1/R1b/R2/R4 decision-axis KB (default OFF).",
    )
    p.add_argument(
        "--no-decision-axis-kb",
        dest="decision_axis_kb",
        action="store_false",
        help="Disable the built-in decision-axis KB (default).",
    )
    p.add_argument(
        "--causal-explain",
        dest="causal_explain",
        action="store_true",
        default=False,
        help="CIExplainer-style scaffold attribution + G2TeXPlainer "
             "narrative in traces (default OFF; LLM-free).",
    )
    p.add_argument(
        "--no-causal-explain",
        dest="causal_explain",
        action="store_false",
        help="Disable causal attribution / narrative (default).",
    )
    p.add_argument(
        "--causal-top-l",
        type=int,
        default=5,
        help="How many top-|τ| causal drivers to keep (default 5).",
    )
    p.add_argument(
        "--causal-n-samples",
        type=int,
        default=10,
        help="CIExplainer B: counterfactual draws per feature before "
             "max-|τ| aggregation (default 10).",
    )
    p.add_argument(
        "--config",
        default=os.environ.get("LUNG_AGENT_CONFIG"),
        help="Path to lung_agents/config.yaml. Defaults to the file shipped "
             "next to lung_agents/settings.py.",
    )
    # GraphRAG backend selection
    p.add_argument(
        "--graphrag-backend",
        choices=("null", "embedding", "msft"),
        default=os.environ.get("LUNG_GRAPHRAG_BACKEND", "null"),
        help="Which retriever backend to mount (default OFF / 'null'). "
             "'msft' = official Microsoft GraphRAG; 'embedding' = local KNN; "
             "'null' = no KB (agents use report+image only).",
    )
    p.add_argument(
        "--graphrag-workspace",
        default=os.environ.get("LUNG_GRAPHRAG_WORKSPACE"),
        help="For --graphrag-backend msft: the indexed graphrag root that "
             "contains settings.yaml/output/prompts/.",
    )
    p.add_argument(
        "--graphrag-search",
        choices=("local", "global"),
        default=os.environ.get("LUNG_GRAPHRAG_SEARCH", "local"),
        help="For --graphrag-backend msft: default search mode (overridable per call).",
    )
    p.add_argument(
        "--graphrag-community-level",
        type=int,
        default=int(os.environ.get("LUNG_GRAPHRAG_COMMUNITY_LEVEL", "2")),
    )
    p.add_argument(
        "--graphrag-index",
        default=os.environ.get("LUNG_GRAPHRAG_INDEX"),
        help="For --graphrag-backend embedding: directory containing chunks.jsonl.",
    )
    p.add_argument("--mode", choices=("mas", "single"), default="mas",
                   help="mas = full multi-agent debate; "
                        "single = one direct gpt-4o call per case (baseline).")
    p.add_argument(
        "--judge-models",
        default=None,
        help="Comma-separated 3 model ids for the [Radiologist, Pathologist, "
             "Oncologist] judges. Default: qwen3.7-flash-2026-07-15,"
             "qwen3.7-plus,qwen3.7-plus-2026-05-26.",
    )
    p.add_argument("--max-rounds", type=int, default=4)
    p.add_argument(
        "--debate-style",
        choices=("cross", "summary"),
        default="cross",
        help="cross  = Du et al. 2023 — every judge sees the OTHER judges' "
             "raw round-(k-1) responses and is asked to critique them; "
             "summary = legacy — a moderator condenses each round into a "
             "single brief that every judge then reads.",
    )
    p.add_argument(
        "--early-stop",
        dest="early_stop",
        action="store_true",
        default=True,
        help="Bail out the moment a half-majority is reached (default).",
    )
    p.add_argument(
        "--no-early-stop",
        dest="early_stop",
        action="store_false",
        help="Force the orchestrator to run all max_rounds rounds, even if "
             "consensus is reached early. Use this to actually exercise the "
             "debate dynamics in cross-talk mode.",
    )
    p.add_argument("--concurrency", type=int, default=8,
                   help="How many cases to run in parallel.")
    p.add_argument(
        "--serial-judges",
        action="store_true",
        help="Issue the judges' requests sequentially within each round. "
             "Use this for low-QPS model gateways.",
    )
    p.add_argument(
        "--request-interval",
        type=float,
        default=0.0,
        help="Seconds to wait between serial judge requests (requires "
             "--serial-judges).",
    )
    p.add_argument("--limit", type=int, default=None,
                   help="Stop after N cases (None = full dataset).")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--out-dir", default="./lung_agents_runs")
    p.add_argument("--run-name", default=time.strftime("run_%Y%m%d_%H%M%S"))
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(run_dataset(parse_args()))
