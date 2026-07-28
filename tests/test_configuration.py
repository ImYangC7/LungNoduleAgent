from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from nodule_spotter.detectors import build_detector
from nodule_spotter.inference import MMDetInferencer
from nodule_spotter.settings import SpotterSettings


class ConfigurationTests(unittest.TestCase):
    def test_release_config_builds_three_lazy_experts(self):
        config_path = (
            Path(__file__).resolve().parents[1]
            / "nodule_spotter"
            / "configs"
            / "moe_detection_release.yaml"
        )
        settings = SpotterSettings.load(config_path)
        detectors = [build_detector(spec) for spec in settings.detectors]
        self.assertEqual(
            [detector.name for detector in detectors],
            ["retinanet", "faster_rcnn", "dino"],
        )
        self.assertTrue(all(detector._model is None for detector in detectors))
        self.assertTrue(all(detector.class_ids == (0,) for detector in detectors))
        self.assertEqual(settings.clustering.min_unique_experts, 2)

    def test_mmdet_factory_accepts_hub_spec_without_loading_weights(self):
        detector = build_detector(
            {
                "type": "mmdet",
                "name": "released-model",
                "repo_id": "org/repo",
                "revision": "fixed",
                "config_file": "config.py",
                "checkpoint_file": "weights.pth",
                "class_ids": [0],
            }
        )
        self.assertIsInstance(detector, MMDetInferencer)
        self.assertEqual(detector.class_ids, (0,))
        self.assertIsNone(detector.config_path)

    def test_standalone_settings_include_detectors_and_execution_policy(self):
        config = """\
nodule_spotter:
  detectors:
    - type: classical
      name: smoke
  max_concurrency: 1
  fail_fast: true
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
        self.assertTrue(settings.fail_fast)
        self.assertEqual(settings.max_masks, 2)
        self.assertEqual(settings.clustering.min_unique_experts, 1)

    def test_settings_reject_empty_detector_roster(self):
        config = "nodule_spotter:\n  detectors: []\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(config, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "at least one detector"):
                SpotterSettings.load(path)


if __name__ == "__main__":
    unittest.main()
