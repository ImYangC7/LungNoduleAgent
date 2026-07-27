# YOLOv8 配置与使用说明

## 1. 安装 Ultralytics YOLOv8
```bash
pip install ultralytics
```

## 2. 数据集结构
- /data3/wangchangmiao/jinhui/lnagent/beida_yolo/
    - train/
        - images/  # 训练图片
        - labels/  # 训练标签
    - val/
        - images/  # 验证图片
        - labels/  # 验证标签
    - test/
        - images/  # 测试图片
        - labels/  # 测试标签

## 3. 数据集配置文件
- beida_yolo.yaml  示例：
```yaml
path: /data3/wangchangmiao/jinhui/lnagent/beida_yolo
train: train/images
val: val/images
test: test/images
names:
    0: nodule
```

## 4. 训练命令
```bash
yolo detect train data=/data3/wangchangmiao/jinhui/lnagent/nodule_spotter/configs/yolov8/beida_yolo.yaml model=yolov8s.pt epochs=100 imgsz=800 project=/data3/wangchangmiao/jinhui/lnagent/nodule_spotter_run/yolov8

```

## 5. 测试
```bash
yolo detect val data=/data3/wangchangmiao/jinhui/lnagent/nodule_spotter/configs/yolov8/beida_yolo.yaml model=/data3/wangchangmiao/jinhui/lnagent/nodule_spotter_run/yolov8/train/weights/best.pt split=test project=/data3/wangchangmiao/jinhui/lnagent/nodule_spotter_run/yolov8/test
```

## 6. 纯推理
```bash
yolo detect predict data=/data3/wangchangmiao/jinhui/lnagent/nodule_spotter/configs/yolov8/beida_yolo.yaml model=/data3/wangchangmiao/jinhui/lnagent/nodule_spotter_run/yolov8/train/weights/best.pt source=/data3/wangchangmiao/jinhui/lnagent/beida_yolo/test/images project=/data3/wangchangmiao/jinhui/lnagent/nodule_spotter_run/yolov8/predict

```

## 7. 注意事项
- 推荐用 process/coco2yolo.py 脚本自动转换 COCO 标注为 YOLO 格式。

