# Third-Party Attribution

## MMDetection

Files under `nodule_spotter/mmdet/`, `nodule_spotter/tools/`, and most model
configs under `nodule_spotter/configs/` are based on
[MMDetection 3.3.0](https://github.com/open-mmlab/mmdetection/tree/v3.3.0).

```
Copyright 2018-2023 OpenMMLab
Licensed under the Apache License, Version 2.0
```

The retained upstream license is available at `nodule_spotter/LICENSE`.

## Ultralytics

`nodule_spotter/detectors/yolo.py` is an optional interoperability adapter for
user-supplied Ultralytics models. Ultralytics is not vendored in this
repository and remains subject to its own software and model license terms.

## NVIDIA DAM (Describe Anything Model)

Files in `simulated_radiologist/dam/` are adapted from the
[NVIDIA DAM](https://github.com/NVlabs/describe-anything) project.

```
Copyright 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
Licensed under the Apache License, Version 2.0
```

The model weights (`nvidia/DAM-3B`) are distributed separately by NVIDIA
under the same license and must be downloaded independently via
`huggingface-cli download nvidia/DAM-3B`.

## LLaVA Architecture

Files in `simulated_radiologist/dam/model/` include code adapted from
[LLaVA](https://github.com/haotian-liu/LLaVA):

```
Copyright 2023 Haotian Liu
Licensed under the Apache License, Version 2.0
```
