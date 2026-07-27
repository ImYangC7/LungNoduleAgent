# Nodule Spotter

> 基于混合专家模型（MoE）+ 掩码聚类 + VLM 评判面板的肺结节检测流水线。

---

## 目录

- [概述](#概述)
- [流水线架构](#流水线架构)
- [模块说明](#模块说明)
- [安装](#安装)
- [快速开始](#快速开始)
- [训练](#训练)
- [评估](#评估)
- [配置](#配置)
- [项目结构](#项目结构)

---

## 概述

Nodule Spotter 实现了 LungNoduleAgent 论文中的第一个核心模块——**肺结节自动检测**。其输入是 CT 切片图像，输出是经过多模型协同验证的结节掩码。

核心思路：**多个检测模型并行运行**（混合专家），利用 IoU 距离聚类合并重叠预测，再借助多个 VLM（视觉语言模型）组成的评判面板进行最终裁决，从而大幅降低假阳性率。

---

## 流水线架构

```
CT 切片
  │
  ▼
┌─────────────────────────────────┐
│   Mixture of Experts (MoE)      │  N 个检测模型并行推理
│   MMDetInferencer × N           │  → list[MaskCandidate]
└─────────────────────────────────┘
  │
  ▼
┌─────────────────────────────────┐
│   Mask Clustering               │  DBSCAN (距离 = 1 - IoU)
│   MaskClusterer                 │  → list[ClusterResult]
└─────────────────────────────────┘
  │
  ▼
┌─────────────────────────────────┐
│   Judging Panel (可选)          │  VLM 投票: Score = Σ Sign(V_j)·C_j
│   JudgingPanel + VLMJudge × M   │  Score > 0 → 接受
└─────────────────────────────────┘
  │
  ▼
最终掩码 M  (SpotterOutput)
```

---

## 模块说明

| 文件 | 作用 |
|------|------|
| `pipeline.py` | 顶层入口 `NoduleSpotter`，串联三个阶段 |
| `moe.py` | `MixtureOfExperts`，异步并发运行所有检测器 |
| `inference.py` | `MMDetInferencer`，封装 MMDetection 模型推理 |
| `clustering.py` | `MaskClusterer`，基于 IoU 的 DBSCAN 聚类 |
| `judging_panel.py` | `JudgingPanel` + `VLMJudge`，VLM 共识评判 |
| `types.py` | 共享数据类：`MaskCandidate`、`ClusterResult`、`SpotterOutput` 等 |
| `image_utils.py` | VLM 输入图像构建（`overlay` / `pair` 模式） |
| `settings.py` | `config.yaml` 加载与参数校验 |
| `evaluate_detection.py` | 批量检测评估，输出 IoU / Dice / Recall |
| `train.py` | 基于 MMDetection 的模型训练入口 |

---

## 安装

### 1. 创建环境

```bash
conda create -n nodule_spotter python=3.10 -y
conda activate nodule_spotter
```

### 2. 安装 PyTorch（以 CUDA 11.7 为例）

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu117
```

### 3. 安装 MMDetection 依赖

```bash
pip install mmengine "mmcv>=2.0.0rc4,<2.2.0"
pip install -e .  # 使用项目内置 mmdet
```

### 4. 安装其他依赖

```bash
pip install -r requirements/runtime.txt
pip install scikit-learn pillow pyyaml litellm
```

### 5. 安装 EasyAgent（VLM 评判面板所需）

```bash
pip install -e ../EasyAgent
```

---

## 快速开始

### 仅检测+聚类（无 VLM 评判）

```python
import asyncio
import numpy as np
from nodule_spotter import NoduleSpotter, MixtureOfExperts, MaskClusterer
from nodule_spotter.inference import MMDetInferencer

# 初始化检测器（可传入多个，组成 MoE）
inferencer = MMDetInferencer(
    config_path="nodule_spotter_run/beida-retinanet/beida-retinanet_r18_fpn_1x_coco.py",
    checkpoint_path="nodule_spotter_run/beida-retinanet/best_coco_bbox_mAP_epoch_22.pth",
    score_thr=0.3,
    device="cuda:0",
    name="retinanet",
)

spotter = NoduleSpotter(
    moe=MixtureOfExperts([inferencer]),
    clusterer=MaskClusterer(eps=0.5, min_samples=2),
    # panel=None  → 跳过 VLM 评判，直接接受非噪声簇
)

ct_slice = np.array(...)  # H×W uint8 图像
output = asyncio.run(spotter.spot_slice(ct_slice, slice_idx=0))
print(f"检测到结节数: {len(output.final_masks)}")
```

### 完整流水线（含 VLM 评判）

```python
from nodule_spotter import NoduleSpotter, MixtureOfExperts, MaskClusterer, JudgingPanel, VLMJudge
from nodule_spotter.settings import SpotterSettings

settings = SpotterSettings.load("nodule_spotter/config.yaml")

# 构建评判面板（多个 VLM 投票）
judges = [
    VLMJudge(name=j.name, model=j.spec.litellm_model())
    for j in settings.panel.judges
]
panel = JudgingPanel(
    judges=judges,
    accept_threshold=settings.panel.accept_threshold,
)

spotter = NoduleSpotter(
    moe=MixtureOfExperts([inferencer]),
    clusterer=MaskClusterer(**vars(settings.clustering)),
    panel=panel,
)
```

---

## 训练

使用 `train.py` 和 `configs/` 下的配置文件训练检测器：

```bash
# 训练 RetinaNet（北大数据集）
python nodule_spotter/train.py \
    nodule_spotter/configs/retinanet/beida-retinanet_r18_fpn_1x_coco.py \
    --work-dir nodule_spotter_run/beida-retinanet

# 训练 Faster R-CNN（深圳数据集）
python nodule_spotter/train.py \
    nodule_spotter/configs/faster_rcnn/shenzhen-faster-rcnn_r50_fpn_1x_coco.py \
    --work-dir nodule_spotter_run/shenzhen-faster-rcnn \
    --amp
```

`configs/` 目录支持的架构：`retinanet`、`faster_rcnn`、`dcnv2`、`yolo`、`dino` 等。

---

## 评估

`evaluate_detection.py` 对一批 CT 切片运行完整检测流水线并报告 IoU / Dice / Recall：

```bash
# 多模型联合检测
python -m nodule_spotter.evaluate_detection \
  --images-dir shenzhen_processed/images \
  --masks-dir  shenzhen_processed/masks \
  --config  nodule_spotter_run/shenzhen-retinanet/shenzhen-retinanet_r18_fpn_1x_coco.py \
  --weights nodule_spotter_run/shenzhen-retinanet/best_coco_bbox_mAP_epoch_12.pth \
  --config  nodule_spotter_run/shenzhen-faster-rcnn/shenzhen-faster-rcnn_r50_fpn_1x_coco.py \
  --weights nodule_spotter_run/shenzhen-faster-rcnn/best_coco_bbox_mAP_epoch_12.pth \
  --cluster-min-samples 2 \
  --max-masks 1 \
  --save-predictions \
  --out-dir nodule_spotter_eval/shenzhen_moe
```


```bash
# Evaluate ONLY the COCO test split (same images as DAM / agents eval)
python -m nodule_spotter.evaluate_detection \
    --images-dir shenzhen_processed/images \
    --masks-dir  shenzhen_processed/masks \
    --coco-ann   shenzhen_coco/instances_test.json \
    --config  nodule_spotter_run/shenzhen-retinanet/shenzhen-retinanet_r18_fpn_1x_coco.py \
    --weights nodule_spotter_run/shenzhen-retinanet/best_coco_bbox_mAP_epoch_12.pth \
    --cluster-min-samples 1 \
    --save-predictions \
    --out-dir nodule_spotter_eval/shenzhen_test_pred

# Single-model evaluation (full dir)
python -m nodule_spotter.evaluate_detection \
    --images-dir beida_processed/images \
    --masks-dir  beida_processed/masks \
    --config  nodule_spotter_run/beida-retinanet/beida-retinanet_r18_fpn_1x_coco.py \
    --weights nodule_spotter_run/beida-retinanet/best_coco_bbox_mAP_epoch_22.pth
```

`--save-predictions` writes **at most one** `{stem}.png` PRED mask per image.
Selection order: (1) clusters where multiple detectors **agree**, else
(2) highest mean detector confidence. Stage-2 DAM **trains on GT masks** but
**pipeline-infers on these PRED masks** using the same `lung_eval_split.jsonl`
(COCO test). Pass `--max-masks 0` only if you need every accepted cluster.

评估结果以 JSON 格式保存，包含每张图片的 `best_iou`、`best_dice`、`union_iou` 以及数据集级别的汇总统计。

---

## 配置

复制示例配置并填写 API 信息：

```bash
cp nodule_spotter/config.example.yaml nodule_spotter/config.yaml
```

`config.yaml` 结构：

```yaml
defaults:
  api_base: https://your-endpoint/v1
  api_key:  sk-replace-me
  model:    gpt-4o

nodule_spotter:
  clustering:
    eps: 0.5                 # DBSCAN 邻域半径（IoU 距离）
    min_samples: 2           # 形成核心点的最少邻居数
    binarize_threshold: 0.5  # 平均掩码二值化阈值

  judging_panel:
    accept_threshold: 0.0    # 加权投票分数阈值（> 0 表示接受）
    input_mode: overlay      # overlay（叠加图）或 pair（并排图）
    judges:
      - name: gpt-4o
        model: gpt-4o
      - name: claude
        model: claude-sonnet-4-5
```

---

## 项目结构

```
nodule_spotter/
├── __init__.py            # 公共 API 导出
├── pipeline.py            # NoduleSpotter 顶层流水线
├── moe.py                 # MixtureOfExperts 并发推理
├── inference.py           # MMDetInferencer 推理封装
├── clustering.py          # MaskClusterer DBSCAN 聚类
├── judging_panel.py       # JudgingPanel + VLMJudge
├── types.py               # 共享数据类
├── image_utils.py         # VLM 图像预处理
├── settings.py            # 配置加载
├── evaluate_detection.py  # 批量评估脚本
├── train.py               # 模型训练入口
├── test.py                # 测试脚本
├── configs/               # MMDetection 模型配置
│   ├── retinanet/
│   ├── faster_rcnn/
│   ├── dcnv2/
│   ├── yolo/
│   └── ...
├── mmdet/                 # 项目内置 MMDetection
└── requirements/          # 分类依赖文件
```

---

## 许可证

本项目基于 [Apache 2.0 License](LICENSE)。
