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
