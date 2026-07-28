from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from config import PipelineConfig
from nodule_spotter.detectors import build_detector, register_detector
from nodule_spotter.detectors.base import BaseDetector
from nodule_spotter.settings import SpotterSettings


@register_detector("unit_test_detector")
class _RegisteredDetector(BaseDetector):
    def __init__(self, name: str):
        self.name = name

    def detect(self, slice_image):
        del slice_image
        return []


class ConfigurationTests(unittest.TestCase):
    def test_public_release_config_builds_three_lazy_mmdet_experts(self):
        path = (
            Path(__file__).parents[1]
            / "nodule_spotter"
            / "configs"
            / "moe_detection_release.yaml"
        )
        settings = SpotterSettings.load(path)
        detectors = [build_detector(spec) for spec in settings.detectors]

        self.assertEqual(
            [detector.name for detector in detectors],
            [
                "retinanet_r18_fpn",
                "faster_rcnn_r50_fpn",
                "dino_r50_4scale",
            ],
        )
        self.assertTrue(all(detector._model is None for detector in detectors))
        self.assertTrue(
            all(detector.config_path is None for detector in detectors)
        )
        self.assertTrue(all(detector.class_ids == (0,) for detector in detectors))
        self.assertTrue(all(detector.score_thr == 0.3 for detector in detectors))
        self.assertTrue(all(detector.box_mode == "ellipse" for detector in detectors))
        self.assertTrue(all(detector.device == "cuda:0" for detector in detectors))
        self.assertEqual(
            {detector.revision for detector in detectors},
            {"f49837be54935361660b0fd9104ba52c72859fe3"},
        )
        self.assertEqual(
            {detector.name: detector.checkpoint_sha256 for detector in detectors},
            {
                "retinanet_r18_fpn": (
                    "15b2420592825d5ddff0bf3b4ff8a9beb73fdefd847e274eb558c18"
                    "b906b4f98"
                ),
                "faster_rcnn_r50_fpn": (
                    "fd514f7391ff6121d3d43cf00cc8013a71bfef420e14d1f9a032ff"
                    "276ac8e0b2"
                ),
                "dino_r50_4scale": (
                    "9bae793d81827fb54547e4f0b2ce8f2179c345bfbe85a84fc257207"
                    "6acb00bd0"
                ),
            },
        )
        self.assertEqual(settings.clustering.eps, 0.5)
        self.assertEqual(settings.clustering.min_samples, 2)
        self.assertEqual(settings.clustering.min_unique_experts, 2)
        self.assertEqual(settings.clustering.binarize_threshold, 0.5)
        self.assertEqual(settings.max_concurrency, 1)
        self.assertTrue(settings.fail_fast)
        self.assertEqual(settings.max_masks, 1)
        self.assertEqual(settings.panel.judges, [])

    def test_standalone_settings_include_roster_and_execution_policy(self):
        config = """\
nodule_spotter:
  detectors:
    - type: classical
      name: smoke
  max_concurrency: 1
  fail_fast: false
  max_masks: 2
  clustering:
    eps: 0.4
    min_samples: 1
    min_unique_experts: 1
  judging_panel:
    judges: []
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(config, encoding="utf-8")
            settings = SpotterSettings.load(path)
        self.assertEqual(settings.detectors[0]["name"], "smoke")
        self.assertFalse(settings.fail_fast)
        self.assertEqual(settings.max_masks, 2)
        self.assertEqual(settings.clustering.min_unique_experts, 1)
        self.assertEqual(settings.panel.judges, [])

    def test_settings_reject_empty_detector_roster(self):
        config = "nodule_spotter:\n  detectors: []\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(config, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "at least one detector"):
                SpotterSettings.load(path)

    def test_full_pipeline_config_exposes_moe_policy(self):
        config = """\
stages:
  spotter:
    detectors:
      - type: classical
    max_concurrency: 1
    fail_fast: false
    cluster_min_samples: 1
    cluster_min_unique_experts: 1
    max_masks: 3
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(config, encoding="utf-8")
            settings = PipelineConfig.load(path)
        self.assertEqual(settings.spotter.max_concurrency, 1)
        self.assertFalse(settings.spotter.fail_fast)
        self.assertEqual(settings.spotter.cluster_min_unique_experts, 1)
        self.assertEqual(settings.spotter.max_masks, 3)

    def test_registered_custom_backend_uses_common_interface(self):
        detector = build_detector(
            {"type": "unit_test_detector", "name": "custom-expert"}
        )
        self.assertIsInstance(detector, BaseDetector)
        self.assertEqual(detector.name, "custom-expert")


if __name__ == "__main__":
    unittest.main()
