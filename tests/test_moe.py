from __future__ import annotations

import asyncio
import unittest

import numpy as np

from nodule_spotter.detectors.base import BaseDetector, DetectorProposal
from nodule_spotter.moe import MixtureOfExperts


class _FixedDetector(BaseDetector):
    def __init__(self, name: str, x_offset: int = 0):
        self.name = name
        self.x_offset = x_offset

    def detect(self, slice_image: np.ndarray) -> list[DetectorProposal]:
        mask = np.zeros(slice_image.shape, dtype=np.uint8)
        mask[2:6, 2 + self.x_offset:6 + self.x_offset] = 1
        return [
            DetectorProposal(
                mask=mask,
                confidence=0.8,
                label=0,
                bbox=(2.0, 2.0, 6.0, 6.0),
                meta={"backend": "fake"},
            )
        ]


class _BrokenDetector(BaseDetector):
    name = "broken"

    def detect(self, slice_image: np.ndarray) -> list[DetectorProposal]:
        del slice_image
        raise RuntimeError("synthetic failure")


class _EmptyMaskDetector(BaseDetector):
    name = "empty"

    def detect(self, slice_image: np.ndarray) -> list[DetectorProposal]:
        return [DetectorProposal(mask=np.zeros_like(slice_image))]


class MixtureOfExpertsTests(unittest.TestCase):
    def test_candidates_retain_source_and_audit_metadata(self):
        moe = MixtureOfExperts([_FixedDetector("expert-a")])
        candidates = asyncio.run(
            moe.run_slice(np.zeros((12, 12)), slice_idx=3)
        )
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].source, "expert-a")
        self.assertEqual(candidates[0].slice_idx, 3)
        self.assertEqual(candidates[0].meta["label"], 0)
        self.assertEqual(candidates[0].meta["bbox"], (2.0, 2.0, 6.0, 6.0))
        self.assertEqual(candidates[0].meta["backend"], "fake")

    def test_fail_fast_is_default(self):
        moe = MixtureOfExperts([_FixedDetector("good"), _BrokenDetector()])
        with self.assertRaisesRegex(RuntimeError, "detector 'broken' failed"):
            asyncio.run(moe.run_slice(np.zeros((12, 12))))

    def test_partial_expert_mode_is_explicit(self):
        moe = MixtureOfExperts(
            [_FixedDetector("good"), _BrokenDetector()],
            fail_fast=False,
        )
        candidates = asyncio.run(moe.run_slice(np.zeros((12, 12))))
        self.assertEqual(
            [candidate.source for candidate in candidates],
            ["good"],
        )

    def test_duplicate_names_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "must be unique"):
            MixtureOfExperts(
                [_FixedDetector("duplicate"), _FixedDetector("duplicate")]
            )

    def test_invalid_concurrency_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "max_concurrency"):
            MixtureOfExperts([_FixedDetector("expert")], max_concurrency=0)

    def test_empty_masks_are_dropped(self):
        candidates = asyncio.run(
            MixtureOfExperts([_EmptyMaskDetector()]).run_slice(
                np.zeros((8, 8))
            )
        )
        self.assertEqual(candidates, [])


if __name__ == "__main__":
    unittest.main()
