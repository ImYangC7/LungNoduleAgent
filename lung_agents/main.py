"""Run the lung-nodule multi-agent debate (standalone CLI).

Usage:
    python -m lung_agents.main --limit 20 --max-rounds 3 --verbose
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

from agentbase.model.litellm_model import LiteLLMModel
from agentbase.model.schema import Message

from lung_agents.conversation import (
    AgentResponse,
    ConversationStore,
    RoundRecord,
)
from lung_agents.dataset import LungCase, LungDataset
from lung_agents.labels import (
    ALL_LABELS,
    extract_label_from_response,
)
from lung_agents.graphrag import configure_retriever
from lung_agents.graphrag.config import info as graphrag_info
from lung_agents.graphrag.index_builder import (
    load_retriever_from_index,
)
from lung_agents.judge_agent import JudgeAgent
from lung_agents.orchestrator import DebateOrchestrator, DebateResult
from lung_agents.settings import ModelSpec, Settings
from lung_agents.summary_agent import SummaryAgent

# ── Default paths ──────────────────────────────────────────────────────
ROOT = Path.cwd()
DEFAULT_JSONL = ROOT / "simulated_radiologist/training/lung_train.jsonl"
DEFAULT_IMAGES = ROOT / "shenzhen_processed/images"
DEFAULT_MASKS = ROOT / "shenzhen_processed/masks"
DEFAULT_GT = ROOT / "shenzhen_processed/lung_class.xlsx"

from lung_agents.judges import build_judges



# ── Single-LLM baseline ───────────────────────────────────────────────

SINGLE_SYSTEM_PROMPT = """\
You are a senior thoracic radiologist. Classify the lung nodule shown in
the attached chest CT crop into exactly one of three malignancy classes:

  * AIS — adenocarcinoma in situ (pure ground-glass, lepidic, non-invasive)
  * MIA — minimally invasive adenocarcinoma (≤30mm, solid component ≤5mm)
  * IAC — invasive adenocarcinoma (predominantly solid, or part-solid with
          solid component >5mm, or frank invasive features)

Decision aid:
  * pure ground-glass with no solid component → AIS
  * part-solid GGN, solid component ≤5mm → MIA
  * solid lesion or part-solid with solid component >5mm → IAC

Respond with a brief 2-4 sentence reasoning, then end your message with
EXACTLY this final line (and nothing after it):

JUDGEMENT: <AIS|MIA|IAC>
"""


async def run_single_case(
    case: LungCase, model: LiteLLMModel
) -> DebateResult:
    """One direct LLM call per case (no debate, no tools, no rounds).

    Returns a :class:`DebateResult` with the same shape as the MAS path
    so the surrounding tally / trace code does not need to branch.
    """
    content = JudgeAgent._build_multimodal_content(case.report, case.image_path)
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
    return DebateResult(
        case_id=case.case_id,
        gt_label=case.gt_label,
        predicted_label=label,
        consensus_round=1 if label else None,
        rounds_taken=1,
        conversation=convo,
    )


# ── Runner ────────────────────────────────────────────────────────────

async def run_dataset(args: argparse.Namespace) -> None:
    settings = Settings.load(args.config)
    print(settings.describe())
    print()

    dataset = LungDataset(
        jsonl_path=args.jsonl,
        image_root=args.images,
        gt_xlsx_path=args.gt,
        mask_root=args.masks,
    )
    print(f"GT cases loaded: {dataset.gt_size}")

    # Pick a GraphRAG backend. Three modes:
    #   * msft       — official Microsoft GraphRAG workspace (recommended)
    #   * embedding  — local embedding KNN baseline (no LLM at index time)
    #   * null       — no KB; tool tells agents to fall back on report+image
    backend = (args.graphrag_backend or "null").lower()
    if backend == "msft":
        if not args.graphrag_workspace:
            raise SystemExit(
                "--graphrag-backend msft requires --graphrag-workspace "
                "pointing at the indexed graphrag root (with settings.yaml)."
            )
        # Inject the centralized GraphRAG endpoint into the environment so
        # the workspace's settings.yaml `${GRAPHRAG_*}` placeholders resolve.
        settings.export_graphrag_env()
        settings.write_graphrag_dotenv(args.graphrag_workspace)
        from lung_agents.graphrag import _load_msgraphrag

        retriever = _load_msgraphrag(
            args.graphrag_workspace,
            default_search=args.graphrag_search,
            community_level=args.graphrag_community_level,
        )
        configure_retriever(retriever)
        print(f"GraphRAG (msft) loaded from {args.graphrag_workspace}")
    elif backend == "embedding":
        if not args.graphrag_index:
            raise SystemExit(
                "--graphrag-backend embedding requires --graphrag-index "
                "pointing at a chunks.jsonl directory."
            )
        retriever = load_retriever_from_index(
            args.graphrag_index,
            embedding_model=settings.graphrag_embedding.model,
        )
        configure_retriever(retriever)
        print(f"GraphRAG (embedding) loaded from {args.graphrag_index}")
    print(f"GraphRAG status   : {graphrag_info()}")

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
                SummaryAgent(settings.summary.litellm_model())
                if args.debate_style == "summary"
                else None
            )
            return DebateOrchestrator(
                judges=build_judges(
                    settings,
                    model_names=judge_models,
                    with_graphrag_tool=(args.graphrag_backend != "null"),
                ),
                summary_agent=sa,
                max_rounds=args.max_rounds,
                verbose=args.verbose,
                debate_style=args.debate_style,
                early_stop=args.early_stop,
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

    # Resolve to an absolute path BEFORE creating it. The msft graphrag
    # adapter calls graphrag.config.load_config() which silently chdirs
    # into the workspace; without resolve() the run dir would land under
    # ${graphrag_workspace}/lung_agents_runs/ instead of the cwd.
    run_dir = Path(args.out_dir).resolve() / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Writing traces to: {run_dir}")

    total = 0
    correct = 0
    by_class_total: Counter = Counter()
    by_class_correct: Counter = Counter()
    confusion: dict[str, Counter] = defaultdict(Counter)
    no_consensus = 0
    t_start = time.time()

    cases = list(dataset.iter_cases(limit=args.limit))
    print(f"Cases to run: {len(cases)}")

    sem = asyncio.Semaphore(max(1, args.concurrency))

    async def run_one(case):
        async with sem:
            if mode == "mas":
                orch = build_orchestrator()
                return case, await orch.run(case)
            else:
                return case, await run_single_case(case, single_model)

    tasks = [asyncio.create_task(run_one(c)) for c in cases]

    for fut in asyncio.as_completed(tasks):
        try:
            case, result = await fut
        except Exception as e:
            print(f"  !! case failed: {e}")
            continue
        total += 1

        # Persist trace
        trace = {
            "case_id": result.case_id,
            "gt_label": result.gt_label,
            "predicted_label": result.predicted_label,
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
        help="Which retriever backend to mount. 'msft' = official Microsoft "
             "GraphRAG (recommended); 'embedding' = local KNN baseline; "
             "'null' = no KB (agents fall back on the report+image).",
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
             "Oncologist] judges. Default: gpt-4o,claude-sonnet-4-5,"
             "qwen3-vl-235b-a22b-instruct.",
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
    p.add_argument("--limit", type=int, default=None,
                   help="Stop after N cases (None = full dataset).")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--out-dir", default="./lung_agents_runs")
    p.add_argument("--run-name", default=time.strftime("run_%Y%m%d_%H%M%S"))
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(run_dataset(parse_args()))
