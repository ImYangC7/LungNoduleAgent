# LungNoduleAgent — 训练 / 测试脚本手册

仓库根目录：`lnagent/`。默认从此执行；阶段②需 `cd simulated_radiologist`。

```
CT ──► ① Spotter ──► ② DAM (+ sizer) ──► ③ Doctor Agents ──► AIS/MIA/IAC
       PRED mask       报告 JSONL(+size)     报告+图（可选 scaffold/RAG）
```


| 阶段  | 训练 mask              | 流水线推理 mask                                        | Size                               |
| --- | -------------------- | ------------------------------------------------- | ---------------------------------- |
| ①   | train/val GT         | —                                                 | —（只出 mask）                         |
| ②   | GT                   | ① PRED；`production_infer` **默认内嵌** `nodule_sizer` | 写出 `long/short_diameter_cm`        |
| ③   | API 辩论（可选 scaffold / Stage-I / RAG） | ② 报告 + 图/mask                                     | `--include-size` **ON**：进报告；进 scaffold 需另开 `--use-scaffold` |


```bash
# 0 数据（+ GT size）→ 1 检测写 PRED → 2 DAM+sizer → 3 MAS（默认裸跑；按需开 scaffold/RAG）
```

共享 test：`instances_test.json` ↔ `lung_eval_split.jsonl`（分层 20%，`seed=42`）。  
标签：AIS / MIA / IAC（`lung_class.xlsx`）。换北大：路径改 `beida_*`。

---

## Size（长/短径）

阶段③需要结节尺寸。来源二选一（字段名相同）：


| 来源               | 何时用            | 怎么得到                                                              |
| ---------------- | -------------- | ----------------------------------------------------------------- |
| **Excel GT**     | 离线评测 / 标定 / 消融 | `python process/build_reports_with_size.py` → `*_with_size.jsonl` |
| **nodule_sizer** | 端到端流水线         | `production_infer` 默认 `--measure-size`（不必另跑）                      |


JSONL 字段：`long_diameter_cm`、`short_diameter_cm`、`size_suffix`；caption/pred 末尾可附  
`Nodule size: long diameter X.X cm, short diameter Y.Y cm.`

算法约定（详见 `nodule_sizer/README.md`）：

- 最大连通域 → **caliper 长径** + **ellipse 短径**
- 标定：`0.02806` cm/px（≈ `0.281` mm/px，512²）
- 关掉测量：`--no-measure-size` / `--no-append-size-suffix`
- 只测尺寸：`python -m nodule_sizer.measure_batch --masks-dir ... --out-jsonl ...`

阶段③：报告文本可带 size（`--include-size` 默认 ON）。若开 `--use-scaffold`，  
STRUCTURED_FACTS 写出 `long/short_diameter_mm`；禁止编造未列出的 mm/cm。  
消融：`--no-include-size`。

---

## 数据路径

```
shenzhen_processed/
├── images/  masks/  lung_class.xlsx  tabular_info_eng.xlsx
├── lung_train.jsonl / lung_train_split.jsonl / lung_eval_split.jsonl
├── lung_train_paraphrased.jsonl
└── *_with_size.jsonl          # GT 长/短径（build_reports_with_size.py）
    lung_reports_with_size.jsonl
    lung_train_with_size.jsonl / lung_train_split_with_size.jsonl
    lung_eval_split_with_size.jsonl   ← ③ 默认输入
    lung_train_paraphrased_with_size.jsonl

shenzhen_coco/                 # instances_{train,val,test}.json
nodule_spotter_run/            # 检测权重
nodule_spotter_eval/           # PRED mask（如 shenzhen_test_pred/）
nodule_sizer/                  # mask→cm
simulated_radiologist/checkpoints/
lung_agents/models/stage1_label_clf.joblib
lung_agents_runs/
```

```bash
# 一次性灌 Excel GT size → 全部 *_with_size.jsonl
python process/build_reports_with_size.py
```

---

## ① Nodule Spotter

**训练（示例 RetinaNet）：**

```bash
python nodule_spotter/train.py \
  nodule_spotter/configs/retinanet/shenzhen-retinanet_r18_fpn_1x_coco.py \
  --work-dir nodule_spotter_run/shenzhen-retinanet
```

其它配置见 `nodule_spotter/configs/{retinanet,faster_rcnn,dino,pk_yolo}/`。多卡：`bash nodule_spotter/tools/dist_train.sh <cfg> 4 --work-dir ...`

**写出 PRED mask（供阶段② sizer + DAM，对齐 COCO test）：**

```bash
python -m nodule_spotter.evaluate_detection \
  --images-dir shenzhen_processed/images \
  --masks-dir  shenzhen_processed/masks \
  --coco-ann   shenzhen_coco/instances_test.json \
  --config  nodule_spotter_run/shenzhen-retinanet/shenzhen-retinanet_r18_fpn_1x_coco.py \
  --weights nodule_spotter_run/shenzhen-retinanet/best_coco_bbox_mAP_epoch_100.pth \
  --config  nodule_spotter_run/shenzhen-faster-rcnn/shenzhen-faster-rcnn_r50_fpn_1x_coco.py \
  --weights nodule_spotter_run/shenzhen-faster-rcnn/best_coco_bbox_mAP_epoch_26.pth \
  --config  nodule_spotter_run/shenzhen-dino/shenzhen-dino-4scale_r50_8xb2-12e_coco.py \
  --weights nodule_spotter_run/shenzhen-dino/best_coco_bbox_mAP_epoch_12.pth \
  --cluster-min-samples 2 --max-masks 1 --save-predictions \
  --out-dir nodule_spotter_eval/shenzhen_test_pred
```

漏检仍写全黑 PNG；阶段② DAM 对空 mask 回退整图；**空 mask 时 sizer 无有效径**。

---

## ② Simulated Radiologist（DAM + sizer）

```text
图像 + mask → DAM 报告 → nodule_sizer（默认内嵌）→ JSONL(+size) → 阶段③
```


| 场景              | Mask   | Size                   | 命令                                          |
| --------------- | ------ | ---------------------- | ------------------------------------------- |
| 训练              | GT     | 训练 caption **不含** size | `training/train.py`                         |
| 流水线推理           | ① PRED | **默认测**                | `training/production_infer.py`              |
| 只要尺寸            | 任意     | 仅测                     | `python -m nodule_sizer.measure_batch ...`  |
| 灌 Excel GT size | —      | GT                     | `python process/build_reports_with_size.py` |


### 数据准备（一次性）

```bash
cd simulated_radiologist
python training/build_lung_manifest_from_gt.py \
  --images-dir ../shenzhen_processed/images --out training/lung_train.jsonl
python training/split_manifest_from_coco.py \
  --manifest training/lung_train.jsonl --coco-dir ../shenzhen_coco \
  --also-copy-to ../shenzhen_processed
python training/paraphrase_captions.py \
  --input training/lung_train_split.jsonl \
  --output training/lung_train_paraphrased.jsonl --k 4 --concurrency 12
# 可选：回根目录灌 GT size
# cd .. && python process/build_reports_with_size.py
```

### 训练（Tier A）

单卡务必 `CUDA_VISIBLE_DEVICES=0`。LoRA / 全量 LLM 见 `training/README.md`。

**Size 不进训练 caption**（用 `lung_train_paraphrased.jsonl`，不要用 `*_with_size`）：  
DAM 只学形态描述；长/短径在 **推理** 时由 `nodule_sizer` 写入 JSONL，再交给阶段③。  
若用 `lung_train_paraphrased_with_size.jsonl` 训练，模型会学着编造 mm/cm，且与推理时 `append-size-suffix` 重复。

```bash
cd simulated_radiologist
CUDA_VISIBLE_DEVICES=0 python training/train.py \
  --model-path checkpoints/DAM-3B \
  --manifest ../shenzhen_processed/lung_train_paraphrased.jsonl \
  --images-dir ../shenzhen_processed/images \
  --masks-dir ../shenzhen_processed/masks \
  --output-dir checkpoints/dam_lung_tierA \
  --batch-size 4 --num-epochs 3 --lr 1e-4 --gradient-checkpointing
```

### 推理（默认带 size）

默认 `--measure-size` + `--append-size-suffix`。输出 JSONL 含  
`pred`、`long_diameter_cm`、`short_diameter_cm`、`size_suffix`（可直接给阶段③）。  
阶段③报告优先级：`pred` → `caption` → `report`（端到端用 DAM 生成稿；仅 GT JSONL 时回退 `caption`）。

```bash
cd simulated_radiologist
CUDA_VISIBLE_DEVICES=0 python training/production_infer.py \
  --model-path checkpoints/dam_lung_tierA/final \
  --manifest ../shenzhen_processed/lung_eval_split.jsonl \
  --images-dir ../shenzhen_processed/images \
  --masks-dir ../nodule_spotter_eval/shenzhen_test_pred \
  --out-jsonl /tmp/tierA_predictions.jsonl
# → 阶段③: --jsonl /tmp/tierA_predictions.jsonl （已有 size 字段）

# 分轴评估（bf16 + greedy；评估 caption 质量，不必 with_size）
CUDA_VISIBLE_DEVICES=2 python training/evaluate_finetuned.py \
  --model-path checkpoints/dam_lung_tierA/final \
  --eval-manifest ../shenzhen_processed/lung_eval_split.jsonl \
  --images-dir ../shenzhen_processed/images \
  --masks-dir ../nodule_spotter_eval/shenzhen_test_pred \
  --temperature 0.0 --top-p 1.0 --dtype bf16 --out-csv /tmp/eval_tierA.csv
```

生产 checkpoint 约定见 `training/TRAINING_NOTES.md`。

---

## ③ Doctor Agents

```text
JSONL(+size) + 图 [+ mask] → 3× Judge（默认：报告+图像）→ lung_agents_runs/
可选：--use-scaffold / --stage1-prior / --causal-explain / --graphrag-backend / --decision-axis-kb
```

**默认全部关闭（需显式开启）：**


| 开关 | 默认 | 开启 |
| --- | --- | --- |
| scaffold（STRUCTURED_FACTS） | OFF | `--use-scaffold` |
| Stage-I / R1–R4 label prior | OFF | `--stage1-prior`（需同时 `--use-scaffold`） |
| CIExplainer / causal | OFF | `--causal-explain` |
| decision-axis KB | OFF | `--decision-axis-kb` |
| GraphRAG | OFF（`null`） | `--graphrag-backend msft` + `--graphrag-workspace ...` |


非 scaffold 时自动使用**裸 judge 提示词**（只依据报告 + 图像；若开了 GraphRAG 则可调用 `graphrag_search`）。  
`--include-size` 仍默认 ON（报告里保留长/短径文本）。`lung_class.xlsx` 仅作评测 GT。  
消融尺寸：`--no-include-size`。

### Size 输入（二选一）


| 场景                     | `--jsonl`                                            | `--masks`                                      | 径从哪来                             |
| ---------------------- | ---------------------------------------------------- | ---------------------------------------------- | -------------------------------- |
| 离线 / 标定（Excel GT size） | `shenzhen_processed/lung_eval_split_with_size.jsonl` | `shenzhen_processed/masks`（GT）                 | Excel → `long/short_diameter_cm` |
| 端到端流水线（测径）             | `/tmp/tierA_predictions.jsonl`（阶段②输出）                | `nodule_spotter_eval/shenzhen_test_pred`（PRED） | `nodule_sizer` 写入 JSONL          |


要让 STRUCTURED_FACTS 出现 `long/short_diameter_mm`，需同时加 `--use-scaffold --include-size`。

### GraphRAG（怎么开）


| `--graphrag-backend` | 还要传                                                     | 说明                                   |
| -------------------- | ------------------------------------------------------- | ------------------------------------ |
| `null`（默认）           | —                                                       | 不开外部 KB                              |
| `msft`               | `--graphrag-workspace shenzhen_processed/lung_graphrag` | Microsoft GraphRAG（workspace 需已索引） |
| `embedding`          | `--graphrag-index shenzhen_processed/lung_kb_en`        | 本地 embedding KNN                     |


可选：`--decision-axis-kb`；`--graphrag-search local|global`（仅 msft）。

```bash
cp lung_agents/config.example.yaml lung_agents/config.yaml   # 填 api_key / model

# ── 最简（默认）：报告 + 图像，无 scaffold / prior / causal / RAG ──────
python -m lung_agents.main \
  --config lung_agents/config.yaml \
  --jsonl /tmp/tierA_predictions.jsonl \
  --images shenzhen_processed/images \
  --gt shenzhen_processed/lung_class.xlsx \
  --mode mas \
  --judge-models "qwen3.7-flash-2026-07-15,qwen3.7-plus,qwen3.7-plus-2026-05-26" \
  --debate-style summary --max-rounds 3 --concurrency 4 \
  --out-dir lung_agents_runs --run-name ride_bare --limit 10

# ── 只要 GraphRAG（仍无 scaffold）──────────────────────────────────
python -m lung_agents.main \
  --config lung_agents/config.yaml \
  --jsonl /tmp/tierA_predictions.jsonl \
  --images shenzhen_processed/images \
  --gt shenzhen_processed/lung_class.xlsx \
  --mode mas \
  --judge-models "qwen3.7-flash-2026-07-15,qwen3.7-plus,qwen3.7-plus-2026-05-26" \
  --debate-style summary --max-rounds 3 --concurrency 4 \
  --graphrag-backend msft \
  --graphrag-workspace shenzhen_processed/lung_graphrag \
  --graphrag-search local \
  --out-dir lung_agents_runs --run-name ride_rag_only --limit 10

# ── 全开：scaffold + Stage-I prior + causal + msft GraphRAG ────────
python -m lung_agents.main \
  --config lung_agents/config.yaml \
  --jsonl /tmp/tierA_predictions.jsonl \
  --images shenzhen_processed/images \
  --masks nodule_spotter_eval/shenzhen_test_pred \
  --gt shenzhen_processed/lung_class.xlsx \
  --mode mas \
  --judge-models "qwen3.7-flash-2026-07-15,qwen3.7-plus,qwen3.7-plus-2026-05-26" \
  --debate-style summary --max-rounds 3 --concurrency 4 \
  --use-scaffold --include-size --stage1-prior --causal-explain \
  --graphrag-backend msft \
  --graphrag-workspace shenzhen_processed/lung_graphrag \
  --graphrag-search local \
  --out-dir lung_agents_runs --run-name ride_e2e_full --limit 10
```

常用开关：`--use-scaffold` / `--stage1-prior` / `--causal-explain` / `--decision-axis-kb` / `--scaffold-solid-from-mask` / `--no-include-size` / `--limit` / `--mode single`。  
输出：`lung_agents_runs/<run>/<case>.json` + `_summary.json`。

---

## 相关文档


| 文档                                                  | 内容                             |
| --------------------------------------------------- | ------------------------------ |
| `README.md`                                         | 总览                             |
| `nodule_spotter/README.md`                          | 检测                             |
| `nodule_sizer/README.md`                            | 长/短径算法与标定                      |
| `process/build_reports_with_size.py`                | Excel GT → `*_with_size.jsonl` |
| `simulated_radiologist/training/README.md`          | DAM tiers                      |
| `simulated_radiologist/training/TRAINING_NOTES.md`  | 生产约定                           |
| `lung_agents/INSIGHTS.md` / `lung_agents/readme.md` | Agents 消融与快速命令                 |


