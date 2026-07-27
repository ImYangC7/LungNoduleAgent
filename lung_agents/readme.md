```bash
# Smoke (MAS, summary debate)
python -m lung_agents.main \
  --config lung_agents/config.yaml \
  --jsonl shenzhen_processed/lung_eval_split.jsonl \
  --images shenzhen_processed/images \
  --masks shenzhen_processed/masks \
  --gt shenzhen_processed/lung_class.xlsx \
  --mode mas \
  --judge-models "qwen3-vl-235b-a22b-instruct,qwen3-vl-235b-a22b-instruct,qwen3-vl-235b-a22b-instruct" \
  --debate-style summary \
  --max-rounds 3 \
  --limit 5 \
  --concurrency 1 \
  --graphrag-backend null \
  --out-dir lung_agents_runs \
  --run-name tierA_smoke_qwen
```

## Causal explanation (CIExplainer + G2TeXPlainer analogue)

Default **ON** (LLM-free). After each case the runner attaches:

- `causal_attribution` — leave-one-out / density interventions on STRUCTURED_FACTS, ranked by `|τ|`
- `causal_narrative` — 4–6 sentence G2TeX-style text
- `decision_drivers` — prefers causal top drivers when available
- `explanation_fidelity` — whether rule baseline matches GT

```bash
# Explicit (same as default)
python -m lung_agents.main ... --causal-explain --causal-top-l 5

# Ablation: turn off
python -m lung_agents.main ... --no-causal-explain
```

Offline smoke without calling any LLM:

```bash
python -c "
from lung_agents.scaffold import StructuredNoduleScaffold
from lung_agents.causal_explainer import attribute_scaffold, gate_evidence_chunks
from lung_agents.g2texplainer import render_causal_narrative
from lung_agents.graphrag.retriever import RetrievedChunk

s = StructuredNoduleScaffold(
    case_id='demo',
    density='pure_ground_glass',
    soft_signs=['spiculation', 'pleural_indentation'],
    absences=['no_air_bronchogram'],
)
a = attribute_scaffold(s, predicted_label='IAC')
print(a.to_prompt_block())
print(render_causal_narrative(s, a, commit_label='IAC'))

# GraphRAG post-gate demo
chunks = [
    RetrievedChunk('bad', 'Spiculation indicates invasive adenocarcinoma → IAC', 1.0),
    RetrievedChunk('good', 'Pure GGN with spiculation does not mandate IAC; still AIS (overcall trap)', 1.0),
]
kept = gate_evidence_chunks(chunks, a)
print('kept ids:', [c.chunk_id for c in kept])
"
```

```bash
# Offline causal / gate report (no LLM)
python -m lung_agents.evaluate_causal \
  --jsonl shenzhen_processed/lung_eval_split.jsonl \
  --out-json lung_agents_runs/causal_offline_shenzhen.json
```
