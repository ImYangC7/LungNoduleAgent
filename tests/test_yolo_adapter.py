from __future__ import annotations

import unittest

import numpy as np

from nodule_spotter.detectors.yolo import YoloNoduleDetector


class _Tensor:
    def __init__(self, value):
        self.value = np.asarray(value)

    def cpu(self):
        return self

    def numpy(self):
        return self.value


class _Boxes:
    def __init__(self, labels=True):
        self.xyxy = _Tensor([[1, 1, 7, 7], [7, 7, 11, 11]])
        self.conf = _Tensor([0.9, 0.8])
        self.cls = _Tensor([0, 4]) if labels else None

    def __len__(self):
        return 2


class _Result:
    def __init__(self, labels=True):
        self.boxes = _Boxes(labels=labels)
        self.masks = None


class _Model:
    def __init__(self, labels=True):
        self.labels = labels

    def predict(self, *args, **kwargs):
        del args, kwargs
        return [_Result(labels=self.labels)]


class YoloAdapterTests(unittest.TestCase):
    def test_non_nodule_classes_are_filtered_without_loading_weights(self):
        detector = YoloNoduleDetector(
            weights_path="not-loaded.pt",
            class_ids=[0],
        )
        detector._model = _Model()
        proposals = detector.detect(np.zeros((12, 12), dtype=np.uint8))
        self.assertEqual(len(proposals), 1)
        self.assertEqual(proposals[0].label, 0)
        self.assertEqual(proposals[0].bbox, (1.0, 1.0, 7.0, 7.0))
        self.assertEqual(proposals[0].meta["backend"], "ultralytics")

    def test_default_box_mode_is_ellipse(self):
        detector = YoloNoduleDetector(weights_path="not-loaded.pt")
        detector._model = _Model()
        proposal = detector.detect(np.zeros((12, 12), dtype=np.uint8))[0]
        self.assertEqual(detector.box_mode, "ellipse")
        self.assertEqual(proposal.mask[1, 1], 0)

    def test_missing_labels_fail_when_filtering_is_enabled(self):
        detector = YoloNoduleDetector(weights_path="not-loaded.pt")
        detector._model = _Model(labels=False)
        with self.assertRaisesRegex(ValueError, "no class labels"):
            detector.detect(np.zeros((12, 12), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
