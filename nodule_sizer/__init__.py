"""Nodule diameter measurement from binary masks (LungNoduleAgent Stage-2).

Ported from ``LungNoduleAgent/nodule_sizer``. Recommended physical size:

  * long  → caliper (``NoduleSize.best_long_cm``)
  * short → ellipse (``NoduleSize.best_short_cm``)

Default Shenzhen spacing: ``DEFAULT_PIXEL_SPACING_CM = 0.02806``.
"""
from .measure import (
    DEFAULT_PIXEL_SPACING_CM,
    SIZE_SENTENCE,
    NoduleMeasurer,
    NoduleSize,
    measure_nodule,
    size_to_dict,
)

__all__ = [
    "DEFAULT_PIXEL_SPACING_CM",
    "SIZE_SENTENCE",
    "NoduleMeasurer",
    "NoduleSize",
    "measure_nodule",
    "size_to_dict",
]
