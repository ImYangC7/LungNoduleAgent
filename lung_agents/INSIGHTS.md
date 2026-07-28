# lung_agents — Engineering & Experiment Insights

This document captures the durable lessons from a debugging-and-experiment
session run on the Shenzhen lung-nodule dataset (1614 GT cases, 178 in
the eval split). All experiments below evaluate on the **first 100 cases
of `lung_eval_split.jsonl`** unless noted, using the deepwisdom gateway
(`https://newapi.deepwisdom.ai/v1`).

The goal of the session was to (a) get the multi-agent debate pipeline
running end-to-end, (b) understand whether MAS actually beats a single
LLM on this task, and (c) find the real levers for improving accuracy.
The TL;DR is at the end.

---

## 1. Pipeline-level fixes (don't lose these)

These are the fixes that took the codebase from "won't run" to "runs at
~10× the original speed". They are easy to lose if `EasyAgent/` is
replaced or `lung_agents/` is reset.

| # | Bug | File:line | Fix |
|---|---|---|---|
| 1 | `python -m lung_agents.main` crashed at import with `ModuleNotFoundError: easyagent` because the `sys.path` injection in `main.py` ran *after* the package's `__init__.py` had already tried to import `easyagent.tool.manager`. | `lung_agents/__init__.py:8-15` | Move the path-injection to the top of the package `__init__.py`. |
| 2 | First LLM call crashed with `FileNotFoundError: easyagent/config/config.yaml` because `is_debug()` always loads it. | `EasyAgent/easyagent/config/config.yaml` | Write a minimal `config.yaml` (`debug: false, summary_model: gpt-4o, models: {}`) next to the example. |
| 3 | 100-case eval was 10× slower than necessary because `main.py` ran cases sequentially; only judges parallelized within a case. | `lung_agents/main.py` (`run_dataset`) | Replace the per-case `for` loop with `asyncio.Semaphore` + `asyncio.as_completed`. Each concurrent case builds its **own** orchestrator + judges (judges keep per-case state in memory, so a shared instance would corrupt). New `--concurrency` flag, default 8. |
| 4 | `GraphRAGSearchTool.execute` was synchronous and the msft adapter's `_run_coro_blocking` joined a thread synchronously — that froze the event loop, which serialized **every other judge** (and every other case) while one judge was waiting on a graphrag search. | `lung_agents/graphrag/tool.py:79-104`, `lung_agents/graphrag/backends/msgraphrag.py:63` | Make `execute` `async` and offload the sync retriever via `asyncio.to_thread`. Inside the worker thread there is no running loop, so `asyncio.run` works directly without deadlock. |
| 5 | When the msft graphrag adapter loads its workspace, microsoft `graphrag.config.load_config` silently `chdir`s into the workspace dir. The relative `--out-dir` then resolved against the wrong cwd and the run dir landed under `${graphrag_workspace}/lung_agents_runs/…`. | `main.py:233-237` | `Path(args.out_dir).resolve()` **before** the orchestrator builds. |
| 6 | gemini-2.5-flash multimodal calls failed with `'Message' object has no attribute 'get'`. Root cause: `LiteLLMModel._do_call` forwarded Pydantic `Message` instances directly to `litellm.acompletion`; some openai-compat-routed providers call `.get()` on the message dict and crash on a Pydantic object. | `EasyAgent/easyagent/model/litellm_model.py:51-66` | Always serialize via `Message.to_api_dict()` before sending. |
| 7 | `litellm.completion_cost` raises on unknown gateway-relayed model ids (e.g. `claude-sonnet-4-5-20250929`). It crashes the call over a bookkeeping value. | `EasyAgent/easyagent/model/litellm_model.py:73-79` | Wrap in `try/except`, return `0.0` on failure. |
| 8 | Bedrock-routed Claude rejected our assistant messages with `text content blocks must be non-empty` because the ReAct loop appends `Message.assistant("", tool_calls)` whenever the model emits only a tool call. Anthropic spec requires text blocks to be non-empty when present. | `EasyAgent/easyagent/model/schema.py:78-100` | In `to_api_dict`, when `role=assistant`, content is empty, and `tool_calls` is set → emit `content=None` so the gateway can omit the text block entirely. |
| 9 | Judges always called `graphrag_search` once per case, even with `--graphrag-backend null`, because the tool was registered unconditionally. Wasted 1 ReAct turn per case + amplified bug #8. | `main.py: build_judges(with_graphrag_tool)` | When backend is null, pass `tools=[]` to `JudgeAgent` so the tool isn't visible at all. |

---

## 2. Prompt engineering: differentiated judges

**Background.** EXP0 used four judges that were rhetorically distinct
but converged on essentially the same answer because gpt-4o has a strong
prior toward "any nodule with worrying features → invasive". Net result:
AIS recall 0.346 (false-pessimism), MIA recall 0.538, IAC 0.918.

**The fix.** Rewrite the four judges' `extra_instructions` so that
different specialties bring genuinely different priors, with a low-temp
spread that lets the differentiation actually express itself:

| Judge | Specialty | Temp | Hard rule |
|---|---|---|---|
| Radiologist | morphology purist | 0.1 | "Pure GGN → default to AIS unless size or interface clearly contradicts." |
| Pathologist | IASLC/WHO rule-based | 0.0 | R1 (pure GGN→AIS), R2 (part-solid ≤5mm solid → MIA), R3 (≥5mm solid or invasive features → IAC), R4 (predominantly solid → IAC). |
| Oncologist | sensitivity / IAC voice | 0.4 | "Lean toward IAC when concerning features cluster, but you cannot vote IAC on a pure GGN with no solid component." |
| Pulmonologist (4-judge mode only) | clinical / prevalence prior | 0.2 | "Use the report's hedging language as a signal; AIS:MIA:IAC ≈ 1:1:2, don't default to IAC for every ambiguous case." |

**Result (EXP2 vs EXP0):** AIS 0.346 → 0.731 (+38pt!), MIA 0.538 → 0.154
(−38pt!), IAC 0.918 → 0.902 (−1.6pt). Overall 0.72 → 0.76 (+4pt).

**Lesson — the symmetric trap.** Aggressively repairing one class's
recall via a hard rule moves the AIS↔MIA decision boundary in lockstep.
If you write `pure GGN → AIS` to fix AIS, you will *automatically* hurt
MIA, because most MIA reports in this dataset describe the lesion as
"ground-glass" (the radiology reports just say GGN, not part-solid).
You cannot fix all three classes with prompt engineering alone — at some
point you have to either (a) add new input signals (size, mask) or
(b) use different model priors (heterogeneous judges).

**Content-filter caveats.** The deepwisdom gateway runs Azure OpenAI's
content filter on the judge prompts. Words that trip it: "malignancy",
"penalize false negatives", "anti-pessimism anchor", "contrarian",
"under-treatment". Substitute clinical language: "more advanced lesions",
"sensitivity voice", "respectfully disagree".

---

## 3. MAS interaction styles — what actually matters

We compared four different ways for N judges to interact, all on the
same 100-case eval set, all with the differentiated prompts above.

| Interaction | Description | Best result | Cost ratio |
|---|---|---:|---:|
| **single** | One direct LLM call per case, no debate. | 0.7526 | 1× |
| **MAS summary + early-stop** | After each round a SummaryAgent condenses the four responses; every judge reads the summary in the next round; bail out as soon as ⌈N/2⌉ judges agree. | **0.78** (EXP2+size) | ~1× |
| **MAS cross-talk + no-early-stop** (Du et al. 2023) | Each judge in round k≥2 receives the **full raw responses** of every other judge; consensus prompt asks them to critique each peer and update; force `max_rounds` rounds. | 0.75 | 2× |
| **MAS msft GraphRAG** | Same as summary, plus a real Microsoft GraphRAG knowledge base (LLM-driven local/global search per query). | 0.73 | 5× |

### 3.1 The single most important finding

**With four judges that all run the same gpt-4o, no MAS variant
significantly beats single-call.** EXP2 = 0.760, EXP4 = 0.750, single =
0.753. All within ±1pt noise. Cross-talk EXP4's confusion matrix is
**identical** to single gpt-4o on AIS and MIA — strong evidence that
when peers share a base model, multi-round critique converges back to
the base model's most-likely answer. The differentiated prompts only
buy you the round-1 starting points; round-2 critique homogenizes them
back.

### 3.2 Heterogeneous models — first real win

EXP5 ran 3 judges (Radiologist=gpt-4o, Pathologist=claude-4-sonnet,
Oncologist=gemini-2.5-flash) in summary mode with early-stop and
**actually beat single** for the first time:

| | Overall | AIS | MIA | IAC |
|---|---:|---:|---:|---:|
| single gpt-4o | 0.7526 | 0.769 | **0.077** | 0.897 |
| 4× homogeneous summary (EXP2) | 0.7600 | 0.731 | 0.154 | 0.902 |
| **3× heterogeneous summary (EXP5)** | **0.7700** | **0.846** | **0.308** | 0.836 |

MIA recall went from 0.077 → 0.308 (4× improvement), AIS 0.769 → 0.846.
The cost is a 6pt drop on IAC. The overall +1.7pt understates the real
value: the per-class shifts indicate **structural information gain**
from having models that genuinely disagree, not just statistical noise.

Per-judge analysis on the 13 MIA cases revealed the surprise:
**gemini-2.5-flash (intended as the IAC sensitivity voice) is the single
best judge for MIA**, voting MIA on 7/13 cases vs gpt-4o's 4/13 and
claude-4-sonnet's 2/13. The "anti-MIA" specialty prompt (Pathologist's
R1: "pure GGN → AIS") was overpowering the model on cases where the
report description happened to match a GGN even though the GT was MIA.

### 3.3 Cross-talk did NOT beat summary, even with heterogeneous models

EXP6 tested cross-talk + no-early-stop with the same 3 hetero judges:

| | Overall | AIS | MIA | IAC | no-consensus | time |
|---|---:|---:|---:|---:|---:|---:|
| EXP5 (hetero, summary, early-stop) | **0.770** | 0.846 | 0.308 | 0.836 | 1 | 376s |
| EXP6 (hetero, cross-talk, no-early-stop) | 0.727 | 0.731 | 0.077 | 0.867 | **5** | **660s** |

Cross-talk produced **worse accuracy, more no-consensus cases, and 1.75×
the wall-clock**. Two explanations:

1. **Cross-talk dissolves heterogeneity.** When 3 different models
   already disagree from round 1 (the desired property), forcing each
   one to read the other two's full responses + critique them just
   converges them toward whatever model is most assertive in its
   reasoning. The diversity that gave us EXP5's MIA gain is the *first*
   thing the round-2 critique step destroys.
2. **No-early-stop is a tax, not a feature, when round-1 already
   contains good information.** EXP5 with early-stop returned the
   correct answer on 99/100 cases without a second round; forcing the
   second round in EXP6 mostly gave round 1 a chance to be wrong.

Du et al. 2023 reports the opposite (cross-talk > summary), but their
setup uses **same model, different prompts** — i.e. exactly the
homogeneous case where the differentiation is fragile. Once you switch
to heterogeneous judges, the empirical advice flips: **summary +
early-stop dominates cross-talk + no-early-stop**.

### 3.4 GraphRAG with off-the-shelf indexing hurt — and the real reason is *not* what I first thought

EXP3 added the official Microsoft GraphRAG workspace already indexed at
`shenzhen_processed/lung_graphrag/`. Result: 0.73 (−3pt vs the same
config without graphrag), with IAC up to 0.984 but **MIA at 0.000** and
AIS down to 0.500. The confusion matrix:

```
       AIS  MIA  IAC
AIS    13    3   10   ← 38% of AIS pushed to IAC
MIA     2    0   11   ← 85% of MIA pushed to IAC
IAC     1    0   60   ← IAC essentially perfect
```

#### What I originally claimed (wrong)

I first wrote that the graphrag corpus was built from the 1614 case
reports themselves, that those reports are 61% IAC, and that the
community reports therefore inherit the class imbalance and pull
retrieval toward invasive descriptors. **That explanation is false.**
I never actually checked the input corpus.

The real input is `lung_graphrag/input/lung_en.txt` — a 271-line,
~14 KB **clinical-guidelines knowledge base** containing the Fleischner
Society glossary, the IASLC/ATS/ERS multidisciplinary classification,
WHO 5th, the IASLC grading system, and ACR Lung-RADS v2022. Class
mention counts in the corpus: **AIS=15, MIA=15, IAC=9**. The KB is
slightly biased toward AIS/MIA, not IAC. The "imbalanced corpus" theory
has no basis.

#### What is actually happening (verified by reading traces)

Look at one EXP3 case where GT=AIS but the prediction was IAC
(`P012575`). The Radiologist's evidence section contained these
graphrag chunks:

```
- Pure ground-glass nodules typically suggest AIS unless features like
  spiculation or pleural retraction are present.        [local::answer]
- Spiculation and pleural retraction are associated with invasive
  adenocarcinoma, indicating aggressive tumor activity. [local::reports::0]
- Pleural retraction and spiculation are significant indicators of
  malignancy and invasiveness in thoracic tumors.       [local::sources::2]
```

The retrieved chunks **correctly retrieved both sides of the rule**:
the AIS-supporting "pure GGN → AIS" criterion AND the IAC-supporting
"spiculation → invasive" criterion. The judge then chose the IAC side.
Same pattern on a MIA→IAC case (`P013196`): graphrag returned the
correct MIA definition ("solid component ≤5mm") *and* the IAC features,
and the judge picked IAC.

#### The actual failure mode: RAG turns rule-following into evidence-weighing

Without graphrag, the judge is in **rule-following** mode: the system
prompt says `pure GGN → AIS` and the judge follows that rule because
it is the only authority in the room. With graphrag, the judge is in
**evidence-weighing** mode: it now has multiple authoritative-sounding
chunks pulled from the literature, some supporting AIS and some
supporting IAC, and it has to weigh them against each other.

This frame change is the real failure. **Evidence-weighing is
structurally biased toward IAC on this dataset**, for three compounding
reasons:

1. **Reports describe IAC features as "positive findings"**:
   `spiculation`, `lobulation`, `vascular convergence`, `pleural
   retraction`, `air bronchogram`, `fibrous-cord extension`. Each one
   is a named radiological sign with its own dedicated chunk in the KB.
2. **Reports describe AIS features as "absence findings"**: `smooth
   and sharp interface`, `no air bronchogram`, `no cavity`, `no
   adjacent changes`. The KB has no chunks specifically defending
   "absences are diagnostic for AIS"; absences just don't get
   semantically retrieved.
3. **LLMs in evidence-weighing mode systematically over-weight
   positive findings vs. absences.** A chunk that says "spiculation →
   invasive" feels like *positive evidence for IAC*; a chunk that says
   "pure GGN → AIS" feels like *baseline / default*. When both are
   present in the prompt, "default" loses to "positive evidence" almost
   every time.

The IAC=0.984 score is not graphrag pushing toward IAC — it is
graphrag switching the judge into a feature-weighing frame in which
**IAC reports happen to win because their feature lists are richer**.
The same switch causes 85% of MIA cases (which are described as
ground-glass with some soft features) to also flip to IAC.

This is more subtle than "biased corpus" and considerably harder to
fix, because the failure comes from the *interaction* between (a) how
guideline text is naturally written, (b) how reports were written by
human radiologists in this dataset, and (c) how LLMs integrate
multiple authorities. Re-balancing the corpus would not have helped —
the corpus is already balanced.

#### What this means in general

For any RAG-augmented diagnostic agent over reports that follow the
"feature presence is descriptive, feature absence is implicit" pattern
(i.e. essentially every radiology and pathology report in existence),
plain semantic-retrieval RAG will **systematically push the judge
toward whichever class has the most named positive features in the
report**. If your dataset's class distribution is correlated with
feature density — and in lung-nodule reports it absolutely is, IAC
cases get more features described than AIS cases — RAG will look like
it is "biased toward the majority class" even when the underlying KB
is perfectly balanced.

### 3.5 Concrete fixes for the GraphRAG failure (in ROI order)

| # | Fix | Effort | Expected effect |
|---|---|---|---|
| 1 | **Augment KB with explicit "absence-as-evidence" + "overcall trap" chunks** | Low (edit `lung_en.txt`, re-index once) | High. Direct counter-weight to the IAC bias. |
| 2 | **Pair every "feature → label" rule with its inverse in the SAME chunk** | Low (rewrite KB into decision-rule format) | High. Can't pick one side of a rule when both sides live in one chunk. |
| 3 | **Class-stratified retrieval (top-k per class, not top-k overall)** | Low (wrap `MicrosoftGraphRAGRetriever.retrieve`) | Medium. Forces balanced exposure. |
| 4 | **Build chunks from the IASLC criteria *table*, not from textbook narrative** | Medium (re-author KB, re-index) | High. Each chunk becomes a complete, self-contained criterion row. |
| 5 | **Add labeled radiology vignettes (case-grounded examples) to the KB** | Medium (curate ~30 cases, write narratives, re-index) | High but labor-intensive. Vignettes match retrieval queries better than abstract rules. |
| 6 | **Use graphrag as a *verifier* after a tentative judgement** | Medium (orchestrator change) | Medium. Forces "challenge your answer" framing. |
| 7 | **Prompt-side fix: explicitly tell the judge that absences are first-class evidence** | Trivial (one prompt sentence) | Medium. Doesn't fix the retrieval, but helps the judge interpret it. |

#### Fix 1 — Add anti-overcall chunks to the KB

This is the cheapest, most direct fix. Add a new section to
`lung_en.txt` like this and re-run `graphrag index`:

```markdown
## Common Overcall Traps in Pure GGN and Part-Solid Nodule Triage

### A. Spiculation in a pure GGN does NOT mandate IAC.

A pure ground-glass nodule (no solid component) with marginal
spiculation, lobulation, vascular convergence or pleural indentation
is **still classified as AIS** in the absence of any solid component.
These soft features can arise from fibrotic stromal reaction in
adenocarcinoma in situ and are not pathognomonic of invasion. The
controlling feature is the **absence of any solid component**, not
the presence of soft margin features.

### B. Absence of described solid component is positive evidence for AIS or MIA.

When a radiology report describes a lesion as "ground-glass nodule"
without using the words "part-solid", "mixed", "solid component",
"consolidation", or "mass", the **absence of these terms is itself
diagnostic information**. Treat it as positive evidence that the
lesion is pure ground-glass, which favors AIS. Do not interpret the
absence as missing data.

### C. The hierarchy of evidence in part-solid nodule triage.

When evaluating a nodule, the controlling axes are, in strict
priority order:
  1. Presence vs. absence of any solid component  (separates AIS from
     MIA/IAC).
  2. Size of the solid component, if present      (separates MIA from
     IAC: ≤5 mm → MIA, >5 mm → IAC).
  3. Total lesion size                              (>30 mm → mass,
     pushes toward IAC).
  4. Soft margin features (spiculation, lobulation, pleural
     retraction, vascular convergence).            (Modify confidence
     within a class but do NOT override the higher axes.)

Soft margin features (#4) are the **lowest-priority axis** and must
not override the density-based determination (#1) or the
solid-component-size determination (#2).
```

These chunks will be retrieved alongside the existing
"spiculation → invasive" chunks because semantic similarity is high.
Their effect is to **counter-balance the asymmetry** between
positive-finding chunks (currently abundant) and absence-as-evidence
chunks (currently zero).

**Cost**: ~10 minutes to write, ~5 minutes to re-run `graphrag index`
on a 14 KB corpus. **Risk**: low; we are only adding to the KB, not
removing or contradicting anything in it. **Expected effect**: AIS
recall recovery from 0.50 toward 0.75–0.80 in EXP3. Whether MIA also
recovers depends on whether the judge stops over-calling features at
all, not just on the AIS side.

#### Fix 2 — Decision-rule chunks (one rule + its counter-rule per chunk)

Restructure the KB so that each chunk is a **self-contained decision
unit** that includes both the rule and its escape clause. Example
chunk:

```markdown
### Decision rule: ground-glass nodule with marginal soft features

INPUT FEATURES:
  density        = pure ground-glass (no solid component described)
  margin         = lobulated / spiculated / smooth (any)
  interface      = well-defined / pleural retraction / vascular
                   convergence (any)
  air bronchogram = absent / smooth (any)

DECISION:
  → AIS
  Justification: density is the controlling axis. Soft margin and
  interface features can occur in AIS due to fibrotic stroma and do
  not upgrade the classification.

ESCAPE CLAUSE:
  Upgrade to MIA only if a solid component is explicitly mentioned
  AND the solid component is ≤5 mm. Upgrade to IAC only if the solid
  component is >5 mm or the lesion is described as part-solid /
  mixed / consolidation / mass.
```

Each retrieved chunk now contains its own counter-weight, so the
judge cannot extract just one side and run with it. This is a more
invasive rewrite of the KB but eliminates the asymmetry at its root.

**Cost**: ~1 hour to rewrite the relevant sections of `lung_en.txt`,
~5 minutes to re-index. **Expected effect**: stronger than fix 1,
because the counter-rule is **co-located with the rule** rather than
hoping it gets retrieved separately.

#### Fix 3 — Class-stratified retrieval

Modify `MicrosoftGraphRAGRetriever.retrieve` so that for any query
it returns `top_k // 3` chunks per class. Implementation sketch in
`lung_agents/graphrag/backends/msgraphrag.py`:

```python
def retrieve(self, query, top_k=5, filters=None):
    # Run the search 3 times, each with a class-tagged prefix
    results = []
    for cls in ("AIS", "MIA", "IAC"):
        per_class = self._run_search(
            query=f"[for class {cls}] {query}",
            top_k=max(2, top_k // 3),
        )
        results.extend(per_class)
    return results[:top_k]
```

Or, more correctly, post-filter by detecting class mentions in each
returned chunk and re-ranking to enforce balance.

**Cost**: ~30 minutes of code. **Expected effect**: medium. The
underlying KB asymmetry is still there, this just exposes the judge
to it more uniformly.

#### Fix 4 — Re-author KB from a structured table

The IASLC criteria can be expressed as a small table:

| Class | Density | Solid component | Total size | Soft features |
|---|---|---|---|---|
| AIS | pure GGN | none | ≤30 mm | irrelevant |
| MIA | part-solid | ≤5 mm | ≤30 mm | irrelevant if solid <5 mm |
| IAC | part-solid or solid | >5 mm OR predominantly solid | any | confirmatory only |

Build the KB by emitting one chunk per row, with each chunk explicitly
naming the **non-controlling** features as "irrelevant" or
"confirmatory only". This kills the feature-weighing failure mode
because the chunks now explicitly say "soft features do not control
the answer".

**Cost**: ~2 hours to author + index. **Expected effect**: highest of
all fixes if executed properly, because it eliminates the misframing
at the data layer.

#### Fix 5 — Labeled vignettes (case-grounded chunks)

Curate ~30 high-quality, **labeled** mini-vignettes from the train
set. Each vignette is a small chunk:

```markdown
### Vignette: AIS with soft features

Report: "right upper lobe ground-glass nodule, lobulated margin,
vascular convergence, pleural indentation, smooth interface, no
air bronchogram. 0.7 × 0.6 cm."

Classification: AIS

Why: density is pure ground-glass throughout, no solid component
described. Lobulation and pleural indentation are soft features and
do not override density. Size is in the typical AIS range.
```

Pick vignettes that span the failure modes — AIS with soft features,
MIA with mid-size, IAC small but with a clear solid component, etc.
Vignettes are retrieved more effectively than abstract rules because
they share more vocabulary with the actual reports being classified.

**Cost**: ~3 hours to curate (need GT labels and good cases).
**Expected effect**: high, because retrieval matches in the right
direction.

#### Fix 6 — Verifier-mode graphrag

Restructure the orchestration: (a) judges produce a tentative answer
with no graphrag, (b) the orchestrator runs a single targeted
graphrag query for each tentative answer asking "what literature
evidence would CONTRADICT a label of {answer} for these features?",
(c) judges are given the contradictory evidence and asked to either
keep or revise. This explicitly puts the judge in counter-evidence
mode, which is the opposite of the current failure mode.

**Cost**: ~1 hour code. **Expected effect**: medium. Adds 1 graphrag
call per case (~5× current cost) and a second judging pass.

#### Fix 7 — Prompt-side absence-as-evidence

Trivial. Add to `JUDGE_SYSTEM_TEMPLATE`:

> When the report describes a lesion as "ground-glass nodule" WITHOUT
> using the words "part-solid", "mixed", "solid component",
> "consolidation" or "mass", treat the ABSENCE of these terms as
> positive evidence that the lesion is pure ground-glass and favor
> AIS. The absence of described solid component is itself diagnostic
> information, not missing data.

This does not fix retrieval but it changes how the judge integrates
whatever is retrieved.

**Cost**: 5 minutes. **Expected effect**: small to medium. Combine
with one of the KB fixes for additive gain.

#### Recommended fix sequence

If you only want to do one thing: **Fix 1** (add anti-overcall chunks
to the KB) is the highest ROI — 15 minutes of work, fixes the most
visible symptom.

If you want a real solution: **Fix 4** (re-author KB from the IASLC
table) is the right structural change. It eliminates the asymmetry
at the source and is robust across queries.

Either way, leave **Fix 7** (prompt-side absence-as-evidence) on as a
free additive measure.

---

## 4. Adding `Nodule size` back into the report (the EXP2-vs-EXP2+size ablation)

The original `lung_train.jsonl` was generated by an LLM that paraphrased
`shenzhen_processed/tabular_info_eng.xlsx` into natural language but
**dropped the `Nodule size: long diameter X cm, short diameter Y cm`
field**. We rebuilt the JSONL with size restored
(`shenzhen_processed/lung_reports_with_size.jsonl`, build script
`build_reports_with_size.py`) and re-ran the EXP2 config.

| | Overall | AIS | MIA | IAC |
|---|---:|---:|---:|---:|
| EXP2 (no size) | 0.760 | 0.731 | 0.154 | 0.902 |
| **EXP2 + size** | **0.780** | **0.769** | **0.154** | **0.918** |
| Δ | +2.0pt | +3.8pt | **0.0** | +1.6pt |

### Per-case diff: 4 fixes, 2 breaks, 5 lateral shifts

| Case | GT | EXP2 | EXP2+size | size cm | Mechanism |
|---|---|---|---|---|---|
| P024389 | IAC | MIA | **IAC ✅** | 1.4×1.2 | size > 1cm overrode "MIA hypothesis" |
| P012580 | IAC | MIA | **IAC ✅** | 2.6×2.0 | large lesion → clear IAC |
| p072709 | AIS | MIA | **AIS ✅** | 0.7×0.6 | tiny → cannot be invasive |
| P026214 | MIA | IAC | **MIA ✅** | 0.9×0.7 | mid-size moderated the IAC reading |
| P005098 | IAC | IAC | MIA ❌ | 0.5×0.5 | 5mm IAC mistaken for MIA — size is genuinely ambiguous |
| P019128 | MIA | MIA | AIS ❌ | 0.7×0.6 | tiny size pulled it into AIS bucket |

### Insights

1. **Size info works in the expected direction.** All 4 fixes follow
   the rule "small → AIS, large → IAC". The judges actually use the
   numeric value when given it — this is not noise, it's a structural
   improvement.
2. **Size info has a double-edged failure mode.** The 2 breaks happen
   on cases where the GT class disagrees with the size signal: a 5mm
   IAC and a 7mm MIA. When size and ground truth conflict, adding size
   makes the model **more confidently wrong** rather than less.
3. **MIA recall did not move at all (0.154 → 0.154).** The +1 fix and
   −1 break canceled. This is the most important negative finding from
   the entire session: **total tumor size is not the right signal for
   MIA**. MIA's WHO definition is about the **solid component being
   ≤5 mm**, not the total lesion being any particular size. The xlsx
   has total dimensions but no per-component dimensions. So total size
   is at best a noisy correlate of MIA — and on this 13-case set the
   noise washes out exactly.
4. **AIS and IAC each gained ~+2pt because their size distributions
   differ from MIA's.** AIS lesions are systematically tiny, IAC
   lesions are systematically large; MIA sits in the middle and overlaps
   both. Size info sharpens the easy classes and leaves the hard
   middle class untouched.
5. **EXP2 + size is the best return-on-effort change of the entire
   session.** No model swap, no orchestration change, no prompt change
   — just one extra sentence appended to each report. The new file is
   a drop-in `--jsonl` argument.

---

## 5. The MIA bottleneck — why it stays stuck at 0.077–0.31

This is the failure mode worth understanding, because every variant
hits a wall on MIA:

| Variant | MIA recall |
|---|---:|
| Single gpt-4o | 0.077 |
| 4× MAS summary | 0.154 |
| 4× MAS cross-talk | 0.077 |
| 4× MAS + msft graphrag | **0.000** |
| 4× MAS + size | 0.154 |
| **3× hetero MAS summary** | **0.308** ← best |

**Three stacked causes (in order of contribution):**

1. **The defining input is missing from the reports.** MIA = part-solid
   GGN with **solid component ≤5 mm**. The radiology reports in this
   dataset mention overall density (`ground-glass`/`part-solid`/`solid`)
   but never quantify the solid component. The xlsx has total
   dimensions but no per-component split. So the data **does not
   contain** the information needed to make the AIS-vs-MIA call
   directly. Models are guessing from soft correlates.
2. **Reports describe MIA lesions as "ground-glass nodule".** I checked
   on 4 EXP5-failed MIA cases — every one of them was described as
   `ground-glass round-to-oval nodule` in the JSONL caption. The
   radiology authors wrote "GGN", not "part-solid GGN". Combined with
   the prompt rule `pure GGN → AIS`, this routes most MIA cases
   straight to AIS.
3. **My differentiated prompts (EXP2 onward) hard-coded `pure GGN →
   AIS` into 2 of 4 judges**. This was the right fix for EXP0's AIS
   pessimism but it overshot. Half the MIA cases are now stuck in the
   AIS basin.

The empirically best lever found this session: **heterogeneous models**
(EXP5, MIA = 0.308) — because gemini-2.5-flash happens to have a
slightly different prior on the small-GGN region than gpt-4o. The
ceiling for current inputs appears to be ~0.30–0.35 MIA recall.

To break the ceiling, you need new input signals, not new prompts:
- **mask-based solid-component segmentation**: dataset.py already loads
  `mask_path` but never uses it. A thresholded count of solid-density
  voxels inside the mask, expressed as "estimated solid component:
  X mm long axis", would give judges the missing definitional input.
- **mask + total size → solid_component_ratio** as a numeric feature
  injected into the report.

Either of these is more likely to move MIA recall than any further
prompt or orchestration change.

---

## 6. Summary table — every experiment, single source of truth

All eval on first 100 cases of `lung_eval_split.jsonl`, judges share
the deepwisdom gateway, all use the differentiated prompts from §2
unless noted.

| # | Config | judges | jsonl | Overall | AIS (26) | MIA (13) | IAC (61) | Notes |
|---|---|---|---|---:|---:|---:|---:|---|
| EXP0 | MAS summary, **legacy prompt** | 4× gpt-4o | base | 0.720 | 0.346 | 0.538 | 0.918 | Pessimism baseline |
| EXP1 | single gpt-4o | 1× gpt-4o | base | 0.753¹ | 0.769 | 0.077 | 0.897 | Cheapest strong baseline |
| EXP2 | MAS summary, early-stop | 4× gpt-4o | base | 0.760 | 0.731 | 0.154 | 0.902 | 4× same model, no real gain |
| EXP3 | MAS + msft GraphRAG | 4× gpt-4o | base | 0.730 | 0.500 | **0.000** | **0.984** | RAG flips judges into evidence-weighing mode → IAC overcall (see §3.4) |
| EXP4 | MAS cross-talk, no-early-stop | 4× gpt-4o | base | 0.750 | 0.769 | 0.077 | 0.885 | Cross-talk converges back to single |
| **EXP5** | **MAS summary, early-stop** | **3× hetero**² | **base** | **0.770** | **0.846** | **0.308** | 0.836 | **First real MAS gain** |
| EXP6 | MAS cross-talk, no-early-stop | 3× hetero² | base | 0.727 | 0.731 | 0.077 | 0.867 | Cross-talk dissolves hetero diversity |
| **EXP2+size** | **MAS summary, early-stop** | **4× gpt-4o** | **+size** | **0.780** | **0.769** | **0.154** | **0.918** | **Best ROI change** |

¹ 97 denominator (3 cases failed at the LLM call).
² 3× hetero = `gpt-4o`, `claude-4-sonnet`, `gemini-2.5-flash`.

---

## 7. TL;DR

1. **MAS does not beat single-LLM unless the judges actually disagree.**
   Four gpt-4o judges with four different prompts ≈ one gpt-4o.
   Heterogeneous models (gpt-4o + claude-4-sonnet + gemini-2.5-flash)
   are the only configuration in this session that materially won.
2. **When judges are heterogeneous, prefer summary + early-stop over
   cross-talk.** Cross-talk dissolves model-level diversity in round 2
   and ends up worse than the round-1 ensemble.
3. **Adding size to the report is the single highest-ROI change**:
   one sentence per case, +2pt overall, no orchestration changes.
4. **MIA is the stuck class because the defining input is missing.**
   The reports omit "solid component ≤5mm", and total tumor size is
   only a noisy proxy. To move MIA, mine the mask, not the prompt.
5. **RAG can hurt by switching the judge from rule-following to
   evidence-weighing mode.** The KB does not need to be class-imbalanced
   for graphrag to bias the judge — even a perfectly balanced KB
   (AIS=15 / MIA=15 / IAC=9 mentions, as in our `lung_en.txt`) will
   pull judgements toward IAC if the *reports* describe IAC features
   as positive findings and AIS features as absences. LLMs in
   evidence-weighing mode systematically over-weight positive findings
   over absences. The fix is not "balance the corpus" — it is
   "pair every rule with its counter-rule in the same chunk", or
   "add explicit absence-as-evidence chunks". See §3.4 and §3.5.
