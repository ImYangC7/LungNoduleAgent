# LungNoduleAgent

Collaborative multi-agent system for precision diagnosis of lung nodules on
CT scans. Re-implementation of the three-module clinical workflow proposed in
[_LungNoduleAgent_ (Yang et al., arXiv:2511.21042)](https://arxiv.org/abs/2511.21042):

```
CT volume ──► ① Nodule Spotter ──► ② Simulated Radiologist ──► ③ Doctor Agent System ──► Final Diagnosis
              Mixture of Experts     Focal Prompting + DAM        Medical GraphRAG +
              + Mask Clustering      (localized CT report)        Multi-Agent Debate
              + VLM Judging Panel
```

See `static/main_figure.jpg` for the full architecture diagram.

---

## Modules

| # | Module | Directory | Role |
|---|---|---|---|
| ① | **Nodule Spotter** | `nodule_spotter/` | Detects nodules on 2D slices. Multiple detection experts run in parallel; DBSCAN over `1 - IoU` groups overlapping masks; a VLM judging panel vetoes false positives via weighted `sign × confidence` voting. |
| ② | **Simulated Radiologist** | `simulated_radiologist/` | Mask-conditioned region captioner. LLaVA-style VLM (SigLIP + Context Provider + LLaMA) fine-tuned on lung nodules, producing a localized CT report per `(image, mask)` pair. |
| ③ | **Doctor Agent System** | `lung_agents/` | 3–5 heterogeneous specialist agents (Radiologist / Pathologist / Oncologist / …) debate over the image + CT report. Grounded on a Microsoft GraphRAG knowledge base built from IASLC / WHO / Lung-RADS guidelines. Consensus → final AIS / MIA / IAC diagnosis. |
| — | Shared framework | `EasyAgent/` | ReAct / Tool / Sandbox agent scaffolding used by module ③ (and by the judging panel in ①). |
| — | Private data | Not distributed | The private clinical images, annotations, and derived patient-level artifacts are not part of this repository. |

---

## Directory layout

```
lnagent/
├── README.md                           (this file)
├── .gitignore
├── static/                              paper figures
│
├── EasyAgent/                          shared agent framework
│
├── nodule_spotter/                     ① Nodule Spotter
│   ├── detectors/  {base,yolo,classical,placeholders}.py
│   ├── moe.py          Mixture of Experts runner
│   ├── clustering.py   DBSCAN over 1 - IoU
│   ├── judging_panel.py  VLM consensus (sign × confidence)
│   ├── pipeline.py     NoduleSpotter orchestrator
│   └── evaluate_detection.py / train.py / main.py  CLIs
│
├── simulated_radiologist/              ② Simulated Radiologist
│   ├── dam/                            model source (LLaVA + SigLIP + ContextProvider)
│   ├── training/                       fine-tuning + batch inference + eval
│   │   ├── production_infer.py         canonical bf16/greedy inference CLI
│   │   ├── evaluate_finetuned.py       per-axis accuracy eval
│   │   ├── train.py                    Tier-A/B/C fine-tuning entry
│   │   └── lung_{train,eval_split,…}.jsonl  manifests
│   ├── evaluation/                     upstream DAM DLC-Bench scripts
│   └── dam_server.py                   OpenAI-compatible HTTP server
│
├── lung_agents/                        ③ Doctor Agent System
│   ├── judge_agent.py / summary_agent.py
│   ├── orchestrator.py                 debate loop (cross-talk / summary mode)
│   ├── graphrag/                       Microsoft GraphRAG adapter
│   ├── main.py                         main CLI
│   ├── config.example.yaml             template (copy to config.yaml + fill in key)
│   └── INSIGHTS.md                     experimental log: what works, what doesn't
│
└── data/                               user-provided data (gitignored)
```

---

## Quick start

The three modules are independently runnable and can be composed end-to-end.

### ① Nodule Spotter — released detector ensemble

The public detector release contains RetinaNet, Faster R-CNN, and DINO
inference checkpoints, available from the
[Hugging Face DetectionModel release](https://huggingface.co/YangC777/LungNoduleAgent/tree/main/DetectionModel).
The code uses an MoE-style parallel detector ensemble; it does not contain a
learned sparse router.

Install a PyTorch build appropriate for the target CUDA runtime, then:

```bash
pip install -e ".[detection]"

python -m nodule_spotter.main \
  --config nodule_spotter/configs/moe_detection_release.yaml \
  --slices-dir /path/to/grayscale-ct-slices \
  --out-dir outputs/moe-detection
```

The pinned Hugging Face artifacts are downloaded lazily on first inference.
The default release configuration runs detectors sequentially to limit GPU
memory use, filters all three models to nodule class `0`, and requires
agreement from at least two distinct experts.

Optional Ultralytics YOLO models can be supplied separately with
`type: yolo`; no lung-nodule YOLO checkpoint is included in this release.

### ② Simulated Radiologist — localized CT report generation

Point at a fine-tuned DAM checkpoint (e.g. `dam_lung_pathology_v5/final`):

```bash
# Single sample — caption to stdout
python simulated_radiologist/training/production_infer.py \
    --model-path simulated_radiologist/checkpoints/dam_lung_pathology_v5/final \
    --image P0001201-1.png --mask P0001201-1.png \
    --images-dir shenzhen_processed/images --masks-dir shenzhen_processed/masks

# Batch over a manifest
python simulated_radiologist/training/production_infer.py \
    --manifest  simulated_radiologist/training/lung_eval_split.jsonl \
    --out-jsonl /tmp/v5_predictions.jsonl

# OpenAI-compatible HTTP server (for downstream agents to query)
python simulated_radiologist/dam_server.py \
    --model-path simulated_radiologist/checkpoints/dam_lung_pathology_v5/final \
    --host 0.0.0.0 --port 8000
```

See `simulated_radiologist/training/README.md` and `TRAINING_NOTES.md` for the
v2 → v6e3 experiment chain and the bf16/greedy lessons baked into the
production script.

### ③ Doctor Agent System — multi-agent debate

```bash
cp lung_agents/config.example.yaml lung_agents/config.yaml
# fill in api_base / api_key / model in config.yaml

python -m lung_agents.main \
    --mode mas \
    --debate-style cross \
    --max-rounds 4 --concurrency 8 --limit 100 \
    --graphrag-backend msft \
    --graphrag-workspace shenzhen_processed/lung_graphrag
```

See `lung_agents/INSIGHTS.md` for the full ablation log — heterogeneous-model
summary debate is the empirically strongest configuration (MIA recall
0.077 → 0.308, overall 0.770 on 100 cases).

---

## Dependencies

| Module | Minimal install |
|---|---|
| ① Nodule Spotter — classical only | `numpy`, `pillow`, `scikit-learn` |
| ① Nodule Spotter — released MMDetection ensemble | `pip install -e ".[detection]"` after installing the appropriate PyTorch build |
| ① Nodule Spotter — optional YOLO | `pip install -e ".[yolo]"` |
| ② Simulated Radiologist | `torch`, `transformers`, `peft`, `pillow`; `fastapi + uvicorn` for the server |
| ③ Doctor Agent System | `litellm`, `pyyaml`, `pandas`, `openpyxl`; optionally `graphrag`, `lancedb` |

The shared `EasyAgent/` package is self-contained inside this repo — no pip
install needed; the modules inject it into `sys.path` on startup.

---

## Citation

```bibtex
@article{yang2025lungnoduleagent,
  title  = {LungNoduleAgent: A Collaborative Multi-Agent System for Precision Diagnosis of Lung Nodules},
  author = {Yang, Cheng and Jin, Hui and Yu, Xinlei and Wang, Zhipeng and
            Liu, Yaoqun and Fan, Fenglei and Lei, Dajiang and Jia, Gangyong and
            Wang, Changmiao and Ge, Ruiquan},
  journal= {arXiv preprint arXiv:2511.21042},
  year   = {2025}
}
```

The Simulated Radiologist module builds on NVIDIA's
[Describe Anything Model](https://github.com/NVlabs/describe-anything) (DAM,
Apache 2.0); see `simulated_radiologist/LICENSE` and `README.md` for
upstream attribution.
