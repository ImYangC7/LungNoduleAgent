from __future__ import annotations

import asyncio
import unittest

import numpy as np

from nodule_spotter.clustering import MaskClusterer
from nodule_spotter.detectors.base import BaseDetector, DetectorProposal
from nodule_spotter.moe import MixtureOfExperts
from nodule_spotter.pipeline import NoduleSpotter
from nodule_spotter.types import MaskCandidate


def _candidate(source: str) -> MaskCandidate:
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[4:10, 4:10] = 1
    return MaskCandidate(mask=mask, slice_idx=0, source=source, confidence=0.9)


class _Detector(BaseDetector):
    def __init__(self, name: str):
        self.name = name

    def detect(self, slice_image: np.ndarray) -> list[DetectorProposal]:
        mask = np.zeros(slice_image.shape, dtype=np.uint8)
        mask[4:10, 4:10] = 1
        return [DetectorProposal(mask=mask, confidence=0.9, label=0)]


class ClusteringAndPipelineTests(unittest.TestCase):
    def test_same_expert_does_not_satisfy_consensus(self):
        clusterer = MaskClusterer(
            eps=0.5,
            min_samples=2,
            min_unique_experts=2,
        )
        clusters = clusterer.cluster([_candidate("a"), _candidate("a")])
        self.assertEqual(len(clusters), 1)
        self.assertTrue(clusters[0].is_noise)

    def test_distinct_experts_satisfy_consensus(self):
        clusterer = MaskClusterer(
            eps=0.5,
            min_samples=2,
            min_unique_experts=2,
        )
        clusters = clusterer.cluster([_candidate("a"), _candidate("b")])
        self.assertEqual(len(clusters), 1)
        self.assertFalse(clusters[0].is_noise)

    def test_fake_detector_pipeline_smoke(self):
        spotter = NoduleSpotter(
            moe=MixtureOfExperts([_Detector("a"), _Detector("b")]),
            clusterer=MaskClusterer(
                eps=0.5,
                min_samples=2,
                min_unique_experts=2,
            ),
            panel=None,
            max_masks=1,
        )
        output = asyncio.run(spotter.spot_slice(np.zeros((16, 16))))
        self.assertEqual(len(output.raw_candidates), 2)
        self.assertEqual(len(output.judged), 1)
        self.assertEqual(len(output.final_masks), 1)
        self.assertEqual(int(output.final_masks[0].sum()), 36)


if __name__ == "__main__":
    unittest.main()
