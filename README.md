# LungNoduleAgent: Collaborative Multi-Agent Lung Nodule Diagnosis

> **AAAI 2026** — "LungNoduleAgent: A Collaborative Multi-Agent System for Precision Diagnosis of Lung Nodules"
> [[arXiv](https://arxiv.org/abs/2511.21042)]

![workflow](./static/workflow.jpg)

Classifies lung adenocarcinoma nodules into **AIS / MIA / IAC** through a four-stage pipeline — nodule detection, sizing, report generation, and multi-agent clinical debate — that mirrors how a real radiology team works.

---

## Quick Start

### Path A — I have masks and reports (no GPU needed)

```bash
pip install litellm pyyaml httpx pillow numpy scipy scikit-image scikit-learn
export OPENAI_API_KEY=sk-...
cp config.single_model.yaml config.yaml

python main.py \
  --config config.yaml \
  --case-id P001 \
  --image  /data/P001_ct.png \
  --mask   /data/P001_mask.png \
  --report "Part-solid ground-glass nodule in the right upper lobe, 12 mm." \
  --gt-label MIA
```

### Path B — CT images only (needs GPU for spotter + DAM)

```bash
pip install litellm pyyaml httpx pillow numpy scipy scikit-image scikit-learn
pip install torch torchvision transformers>=4.41.2 accelerate fastapi uvicorn
huggingface-cli download nvidia/DAM-3B

# Start the DAM report server (keep running in a separate terminal)
python simulated_radiologist/dam_server.py \
  --model-path nvidia/DAM-3B --conv-mode v1 --prompt-mode focal_prompt \
  --port 8000 --workers 1

cp config.example.yaml config.yaml
# Edit config.yaml: fill in API keys under doctor.judges and spotter.panel

python main.py --config config.yaml --case-id P001 \
  --image /data/P001_ct.png --gt-label MIA
```

### Path C — Batch evaluation from JSONL

```bash
# cases.jsonl — one case per line:
# {"case_id":"P001","image_path":"...","mask_path":"...","caption":"report","label":"MIA"}
# mask_path and caption are optional.

python main.py --config config.yaml --jsonl cases.jsonl --limit 100 --run-name exp_v1
```

> **Note**: Nodule Spotter auto-skips when `--mask` is provided, regardless of the `spotter.enabled` setting.

---

## Released Nodule Spotter (MoE Detection)

The public detection release provides the complete backend-independent MoE
pipeline and three lung-nodule experts: RetinaNet R18-FPN, Faster R-CNN
R50-FPN, and DINO R50 4-scale. Their configs and inference checkpoints are
available from
[Hugging Face](https://huggingface.co/YangC777/LungNoduleAgent/tree/main/DetectionModel);
the release config pins the artifact revision and verifies checkpoint hashes.

```bash
pip install -r nodule_spotter/requirements-detection.txt
python -m nodule_spotter.main \
  --config nodule_spotter/configs/moe_detection_release.yaml \
  --slices-dir /path/to/grayscale-ct-slices \
  --out-dir outputs/moe-detection
```

See the [Nodule Spotter guide](nodule_spotter/README.md) for environment setup,
MoE consensus settings, output semantics, and adapters for local MMDetection,
YOLO, or custom experts.

---

## Architecture

```
CT image
   │
   ▼
Stage 1 │ Nodule Spotter       MoE detectors + DBSCAN + VLM panel → mask PNG
   │
   ▼
Stage 2 │ Nodule Sizer         Caliper + ellipse fit → long/short diameter
   │
   ▼
Stage 3 │ Simulated Radiologist  NVIDIA DAM focal prompting → CT report
   │                             (skipped if report provided)
   ▼
Stage 4 │ Doctor Agent System   3 specialist judges (Radiologist / Pathologist /
         │                       Oncologist) debate via ReAct + optional GraphRAG
         │                       Stop when ≥ ceil(N/2) agree
         ▼
     AIS | MIA | IAC  +  JSON trace
```

Each stage can be independently enabled/disabled in `config.yaml`.

---

## Configuration

Only one file is needed to run `main.py`:

```bash
cp config.example.yaml config.yaml      # full 3-model MAS config
# — or —
cp config.single_model.yaml config.yaml # single API key, fastest to start
```

Set API keys via environment variables (never write them to files):

```bash
export OPENAI_API_KEY=sk-...
export ANTHROPIC_API_KEY=sk-ant-...
```

The three judges can each point to a different model and API endpoint:

```yaml
judges:
  - role: radiologist
    model: gpt-4o
    api_base: https://api.openai.com/v1
    api_key: ""
  - role: pathologist
    model: claude-sonnet-4-5
    api_base: https://api.anthropic.com
    api_key: ""
  - role: oncologist
    model: openai/Qwen2.5-VL-72B-Instruct
    api_base: http://localhost:8000/v1
    api_key: dummy
```

Key options: `doctor.mode` (`mas`/`single`), `doctor.debate_style` (`cross`/`summary`), `doctor.max_rounds`, `radiologist.enabled`, `spotter.enabled`, `sizer.pixel_spacing_cm`.

---

## Output

Each case produces a JSON trace:

```jsonc
{
  "case_id": "P001",
  "diagnosis": "MIA",
  "rationale": "...",
  "long_diameter_cm": 1.24,
  "short_diameter_cm": 0.98,
  "gt_label": "MIA",
  "correct": true
}
```

Batch runs also produce `_summary.json` with accuracy and a confusion matrix. With `verbose: true`, a full `*_conversation.json` is saved with each judge's reasoning.

---

## Data & Evaluation

- **Datasets**: Two private sets (1,616 / 386 axial 512×512 slices with masks, morphology attributes, and 3-way malignancy labels) and public LIDC-IDRI (1,018 cases with masks and 1–5 malignancy scores).
- **Metrics**:
  - CT reports: LLM-score (fluency/relevance/consistency/clinical rationality via GPT-4o) and LungDLC-score (attribute QA with positive/negative questions).
  - Malignancy grading: Acc / F1.
  - Detection: mAP / F1.

![eval](./static/eval.jpg)

## Main Results

![table1](./static/table1.jpg)
![table2](./static/table2.jpg)

- Report generation: Highest LungDLC-score across three datasets (e.g., 83.5 on LIDC-IDRI), surpassing GPT-4o, Claude 3.7 Sonnet, Qwen2.5-VL, LLaVA, and medical VLMs.
- Malignancy grading: Acc/F1 notably ahead (e.g., 89.1 / 87.1 on LIDC-IDRI), showing the value of region alignment and multi-round discussion for clinical reasoning.

---

## Citation

```bibtex
@inproceedings{yang2026lungnoduleagent,
  title={LungNoduleAgent: A Collaborative Multi-Agent System for Precision Diagnosis of Lung Nodules},
  author={Yang, Cheng and Jin, Hui and Yu, Xinlei and Wang, Zhipeng and Liu, Yaoqun and Fan, Fenglei and Lei, Dajiang and Jia, Gangyong and Wang, Changmiao and Ge, Ruiquan},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={40},
  number={35},
  pages={29793--29801},
  year={2026}
}
```
