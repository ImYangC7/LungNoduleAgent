from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from nodule_spotter.inference import (
    MMDetInferencer,
    _parse_result,
    _verify_sha256,
)


class _Prediction:
    def __init__(
        self,
        *,
        include_labels: bool = True,
        include_masks: bool = False,
    ):
        self.scores = np.array([0.9, 0.8, 0.1], dtype=np.float32)
        self.bboxes = np.array(
            [
                [1, 1, 5, 5],
                [6, 6, 10, 10],
                [2, 2, 4, 4],
            ],
            dtype=np.float32,
        )
        if include_labels:
            self.labels = np.array([0, 7, 0], dtype=np.int64)
        if include_masks:
            masks = np.zeros((3, 6, 6), dtype=np.uint8)
            masks[0, 1:4, 1:4] = 1
            self.masks = masks


class _Result:
    def __init__(
        self,
        *,
        include_labels: bool = True,
        include_masks: bool = False,
    ):
        self.pred_instances = _Prediction(
            include_labels=include_labels,
            include_masks=include_masks,
        )


class InferenceParsingTests(unittest.TestCase):
    def test_class_and_score_filtering(self):
        proposals = _parse_result(
            _Result(),
            H=12,
            W=12,
            score_thr=0.3,
            box_mode="rect",
            class_ids=[0],
        )
        self.assertEqual(len(proposals), 1)
        self.assertEqual(proposals[0].label, 0)
        self.assertEqual(proposals[0].bbox, (1.0, 1.0, 5.0, 5.0))
        self.assertEqual(int(proposals[0].mask.sum()), 16)

    def test_filter_can_be_disabled_explicitly(self):
        proposals = _parse_result(
            _Result(),
            H=12,
            W=12,
            score_thr=0.3,
            box_mode="ellipse",
            class_ids=None,
        )
        self.assertEqual([proposal.label for proposal in proposals], [0, 7])

    def test_segmentation_mask_is_resized_to_input_shape(self):
        proposals = _parse_result(
            _Result(include_masks=True),
            H=12,
            W=12,
            score_thr=0.3,
            box_mode="rect",
            class_ids=[0],
        )
        self.assertEqual(len(proposals), 1)
        self.assertEqual(proposals[0].mask.shape, (12, 12))
        self.assertGreater(int(proposals[0].mask.sum()), 0)

    def test_missing_labels_fails_when_filtering_enabled(self):
        with self.assertRaisesRegex(ValueError, "has no labels"):
            _parse_result(
                _Result(include_labels=False),
                H=12,
                W=12,
                score_thr=0.3,
                box_mode="rect",
                class_ids=[0],
            )

    def test_local_and_hub_sources_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, "either local"):
            MMDetInferencer(
                config_path="model.py",
                checkpoint_path="model.pth",
                repo_id="org/repo",
                config_file="model.py",
                checkpoint_file="model.pth",
            )

    def test_hub_spec_is_lazy_and_does_not_download_on_construction(self):
        detector = MMDetInferencer(
            repo_id="org/repo",
            revision="fixed-revision",
            config_file="config.py",
            checkpoint_file="weights.pth",
            name="fake",
        )
        self.assertEqual(detector.name, "fake")
        self.assertIsNone(detector.config_path)
        self.assertIsNone(detector.checkpoint_path)

    def test_sha256_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "artifact.bin"
            path.write_bytes(b"lung-nodule-agent")
            _verify_sha256(
                path,
                "0c8aa7d827a1662a49296aaf0a4d261632aa638823be01bb6daa7eb54e16ae57",
            )
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                _verify_sha256(path, "0" * 64)


if __name__ == "__main__":
    unittest.main()
