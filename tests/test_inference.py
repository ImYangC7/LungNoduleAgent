from __future__ import annotations

import unittest

import numpy as np

from nodule_spotter.detectors import build_detector
from nodule_spotter.inference import (
    MMDetInferencer,
    box_to_mask,
    parse_mmdet_result,
)


class _Tensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class _PredInstances:
    def __init__(self, *, include_masks: bool = False):
        self.scores = _Tensor([0.9, 0.8, 0.1])
        self.bboxes = _Tensor(
            [
                [1, 1, 7, 7],
                [7, 7, 11, 11],
                [2, 2, 5, 5],
            ]
        )
        self.labels = _Tensor([0, 4, 0])
        if include_masks:
            masks = np.zeros((3, 6, 6), dtype=np.uint8)
            masks[0, 1:4, 1:4] = 1
            self.masks = _Tensor(masks)
        else:
            self.masks = None


class _Result:
    def __init__(self, *, include_masks: bool = False):
        self.pred_instances = _PredInstances(include_masks=include_masks)


class MMDetAdapterTests(unittest.TestCase):
    def test_factory_builds_lazy_local_adapter(self):
        detector = build_detector(
            {
                "type": "mmdet",
                "config_path": "model.py",
                "checkpoint_path": "weights.pth",
                "name": "local-model",
                "class_ids": [0],
            }
        )
        self.assertIsInstance(detector, MMDetInferencer)
        self.assertEqual(detector.name, "local-model")
        self.assertEqual(detector.class_ids, (0,))
        self.assertIsNone(detector._model)

    def test_class_and_score_filters_do_not_load_a_checkpoint(self):
        proposals = parse_mmdet_result(
            _Result(),
            height=12,
            width=12,
            score_thr=0.3,
            box_mode="rect",
            class_ids=[0],
        )
        self.assertEqual(len(proposals), 1)
        self.assertEqual(proposals[0].label, 0)
        self.assertEqual(proposals[0].bbox, (1.0, 1.0, 7.0, 7.0))
        self.assertEqual(proposals[0].meta["backend"], "mmdet")
        self.assertEqual(int(proposals[0].mask.sum()), 36)

    def test_segmentation_mask_is_resized_to_input_shape(self):
        proposals = parse_mmdet_result(
            _Result(include_masks=True),
            height=12,
            width=12,
            score_thr=0.3,
            box_mode="ellipse",
            class_ids=[0],
        )
        self.assertEqual(proposals[0].mask.shape, (12, 12))
        self.assertGreater(int(proposals[0].mask.sum()), 0)

    def test_default_box_mode_is_ellipse(self):
        detector = MMDetInferencer("model.py", "weights.pth")
        self.assertEqual(detector.box_mode, "ellipse")
        mask = box_to_mask(
            1,
            1,
            7,
            7,
            height=8,
            width=8,
            mode=detector.box_mode,
        )
        self.assertEqual(mask[1, 1], 0)
        self.assertGreater(int(mask.sum()), 0)

    def test_list_factory_validates_pair_count(self):
        with self.assertRaisesRegex(ValueError, "same number"):
            MMDetInferencer.from_lists(["a.py"], ["a.pth", "b.pth"])


if __name__ == "__main__":
    unittest.main()
