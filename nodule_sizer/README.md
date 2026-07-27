# nodule_sizer — Lung Nodule Diameter Measurement from Binary Masks

从二值 mask 图像自动测量肺结节的长径（长径）和短径，并映射到厘米单位。

---

## 算法

### 为什么需要这个模块

`simulated_radiologist` 生成的 CT 报告不含结节尺寸，  
而 `lung_agents` 的分类任务（AIS/MIA/IAC）中结节大小是关键判断依据之一。  
本模块用 mask 填补这一信息缺口，为报告自动追加 `long_diameter_cm / short_diameter_cm`。

### 临床定义

| 指标 | 定义 |
|---|---|
| 长径（长径） | 在二维成像平面内，结节最长的直线测量值（最大卡尺距离） |
| 短径（短径） | 垂直于长径方向的最长直线测量值（宽度） |

### 两种实现方法

#### 卡尺法（Caliper）
1. 对最大连通域取凸包（ConvexHull）
2. 枚举凸包顶点对，找最大欧氏距离 → **长径（像素）**
3. 将所有凸包点投影到长轴垂直方向，取投影跨度 → **短径（像素）**

#### 椭圆拟合法（Ellipse / PCA）
对像素坐标做主成分分析，拟合等效椭圆：  
`主轴长 = 4 × √(最大特征值)`  
`短轴长 = 4 × √(最小特征值)`

与 `skimage.regionprops` 的 `major/minor_axis_length` 定义一致。

#### 验证结论：推荐组合

在 Shenzhen 数据集 1548 个样本上与 GT 标注对比（`validate.py`）：

| 指标 | 方法 | Pearson r | R² | MAE |
|---|---|---:|---:|---:|
| 长径 | **卡尺**（推荐） | 0.749 | 0.550 | 3.4 mm |
| 长径 | 椭圆 | 0.748 | 0.551 | 3.4 mm |
| 短径 | **椭圆**（推荐） | 0.729 | **0.449** | **2.9 mm** |
| 短径 | 卡尺投影 | 0.737 | 0.184 | 3.6 mm |

`NoduleSize.best_long_cm` → 卡尺长径  
`NoduleSize.best_short_cm` → 椭圆短径

**R² 上限约 0.55 的原因**：GT 标注是 3D DICOM 上用电子卡尺手工测量的三维最大径，  
而本模块只能测量该切片上的 2D 截面。大结节在某一特定切片上的截面可能远小于 3D 最大径。

### 像素间距标定

没有 DICOM 元数据时，通过线性回归拟合：

```
GT_long_cm = slope × measured_long_px
```

对 Shenzhen 数据集的标定结果：`0.281 mm/px`（512×512 图像 → FOV ≈ 144 mm）。

---

## 文件结构

```
nodule_sizer/
├── __init__.py      # 导出 measure_nodule, NoduleMeasurer
├── measure.py       # 核心算法（卡尺 + 椭圆，最大连通域过滤）
├── validate.py      # 与 GT 标注的对比验证 + 散点图
└── README.md        # 本文件
```

---

## 快速使用

在 **lnagent 仓库根目录** 执行。

### 1. 单例测量

```python
from nodule_sizer import measure_nodule, DEFAULT_PIXEL_SPACING_CM

size = measure_nodule(
    "shenzhen_processed/masks/p032396.png",
    pixel_spacing_cm=DEFAULT_PIXEL_SPACING_CM,
)
print(size)                 # long/short cm
print(size.size_suffix())   # 论文句式
```

### 2. 批量测量（不调 DAM）

```bash
python -m nodule_sizer.measure_batch \
  --masks-dir nodule_spotter_eval/shenzhen_test_pred \
  --out-jsonl /tmp/pred_sizes.jsonl
```

### 3. 阶段② DAM 推理时自动测量

`production_infer.py` 默认 `--measure-size`，把尺寸写入 JSONL，并追加到报告。

```python
from nodule_sizer import NoduleMeasurer

m = NoduleMeasurer()
m.calibrate(
    jsonl_path="shenzhen_processed/lung_reports_with_size.jsonl",
    masks_dir="shenzhen_processed/masks",
)
# Pixel spacing : 0.02806 cm/px (0.281 mm/px)  R²=0.550
```

### 2. 测量单个 mask

```python
size = m.measure("shenzhen_processed/masks/P012345.png")
print(size)
# long=1.23 cm  short=0.98 cm  [caliper px 43.8×34.9 | ellipse px 41.2×33.1 | ...]

# 推荐字段
print(size.best_long_cm, size.best_short_cm)
```

### 3. 批量追加到报告 JSONL

```python
import json
from pathlib import Path
from nodule_sizer import NoduleMeasurer

m = NoduleMeasurer(pixel_spacing_cm=0.02806)   # 用标定值

with open("simulated_radiologist/training/lung_train.jsonl") as fin, \
     open("lung_train_with_size_auto.jsonl", "w") as fout:
    for line in fin:
        r = json.loads(line)
        mask_path = Path("shenzhen_processed/masks") / r["image"]
        size = m.measure(mask_path) if mask_path.exists() else None
        if size:
            r["long_diameter_cm"]  = round(size.best_long_cm,  2)
            r["short_diameter_cm"] = round(size.best_short_cm, 2)
        fout.write(json.dumps(r, ensure_ascii=False) + "\n")
```

### 4. 运行完整验证

```bash
# 从 lnagent/ 根目录运行
python nodule_sizer/validate.py

# 保存散点图
python nodule_sizer/validate.py --plot
```

---

## 已知局限

| 局限 | 原因 | 影响 |
|---|---|---|
| R² ≈ 0.55（长径） | GT 是 3D 最大径，mask 是单切片 2D 截面 | 误差 ±3.4 mm 均值 |
| 短径 R² ≈ 0.45 | 同上，加上短径更依赖 mask 形状精度 | 误差 ±2.9 mm 均值 |
| 像素间距假设固定 | 不同患者扫描参数不同，实际有波动 | 约 ±0.05 cm/px 的额外误差 |
| 过分割 mask | 部分 mask 包含血管或周围组织 | 长径被高估（pred >> GT） |
| 欠分割/小切片 | 大结节仅露出一小片截面 | 长径被低估（pred << GT） |
