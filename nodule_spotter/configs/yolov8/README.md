# YOLOv8 configuration

YOLO support is an optional backend and is not one of the three released
MMDetection checkpoints.

## Install

```bash
pip install -e ".[yolo]"
```

## Expected dataset layout

```text
data/beida_yolo/
├── train/{images,labels}/
├── val/{images,labels}/
└── test/{images,labels}/
```

The tracked `beida_yolo.yaml` and `shenzhen_yolo.yaml` files use portable
paths under `data/`. The private images and annotations are not distributed.

## Train and evaluate

```bash
yolo detect train \
  data=nodule_spotter/configs/yolov8/beida_yolo.yaml \
  model=yolov8s.pt epochs=100 imgsz=800 project=outputs/yolov8

yolo detect val \
  data=nodule_spotter/configs/yolov8/beida_yolo.yaml \
  model=outputs/yolov8/train/weights/best.pt \
  split=test project=outputs/yolov8-test
```

`process/coco2yolo.py` converts compatible COCO annotations to YOLO format.
