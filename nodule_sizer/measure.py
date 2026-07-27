"""Nodule size measurement from binary CT masks.

Clinical definition
-------------------
长径 (long diameter)  : longest straight-line distance across the nodule
                        in the 2-D imaging plane.
短径 (short diameter) : longest straight-line distance perpendicular to the
                        long axis (width of the nodule along that direction).

Two complementary algorithms are implemented
--------------------------------------------
caliper  — rotating calipers on the convex hull of the LARGEST connected
           component.  Matches how a radiologist places a linear ruler on
           the image.  Sensitive to elongated/irregular shapes but robust
           once scattered artefact pixels are removed.

ellipse  — PCA / second-moment fit of an equivalent ellipse (same formula
           as skimage.regionprops major/minor_axis_length).  Smoother and
           less sensitive to single-pixel outliers on the boundary;
           slightly underestimates diameters for very elongated shapes.

The default (and the one used for cm conversion) is **caliper**.

Pixel spacing calibration
--------------------------
Without DICOM metadata, pixel spacing is estimated by linear regression:

    GT_long_cm  =  slope × measured_long_px

Run  nodule_sizer/validate.py  to calibrate and store the result.
The fitted value for the Shenzhen dataset is ~0.028 cm/px (0.28 mm/px)
with R²~0.54 on long diameter — see validate.py for details on why
R² is limited (3-D GT vs. 2-D slice, over-segmented masks).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image
from scipy.ndimage import label as ndlabel
from scipy.spatial import ConvexHull, QhullError

# Shenzhen CT crop calibration (LungNoduleAgent validate.py).
DEFAULT_PIXEL_SPACING_CM = 0.02806

SIZE_SENTENCE = (
    "Nodule size: long diameter {long:.2f} cm, short diameter {short:.2f} cm."
)


@dataclass
class NoduleSize:
    # ── pixel-space ────────────────────────────────────────────────────
    long_px: float          # caliper long diameter
    short_px: float         # caliper short diameter (perpendicular projection)
    ellipse_long_px: float  # PCA / ellipse major axis
    ellipse_short_px: float # PCA / ellipse minor axis
    area_px: int            # number of pixels in the measured component

    # ── physical (None if pixel_spacing_cm is unknown) ─────────────────
    long_cm: Optional[float]
    short_cm: Optional[float]
    ellipse_long_cm: Optional[float]
    ellipse_short_cm: Optional[float]
    pixel_spacing_cm: Optional[float]

    # ── recommended: best method per axis (validated on Shenzhen dataset) ─
    # long  → caliper (R²=0.550, MAE=3.4 mm)
    # short → ellipse (R²=0.449, MAE=2.9 mm; caliper short R²=0.184)
    @property
    def best_long_cm(self) -> Optional[float]:
        return self.long_cm

    @property
    def best_short_cm(self) -> Optional[float]:
        return self.ellipse_short_cm

    @property
    def best_long_px(self) -> float:
        return self.long_px

    @property
    def best_short_px(self) -> float:
        return self.ellipse_short_px

    def __str__(self) -> str:
        if self.long_cm is not None:
            return (
                f"long={self.best_long_cm:.2f} cm  short={self.best_short_cm:.2f} cm"
                f"  [caliper px {self.long_px:.1f}×{self.short_px:.1f} |"
                f" ellipse px {self.ellipse_long_px:.1f}×{self.ellipse_short_px:.1f} |"
                f" spacing={self.pixel_spacing_cm:.4f} cm/px]"
            )
        return (
            f"long={self.long_px:.1f} px  short={self.ellipse_short_px:.1f} px"
            f"  (caliper long | ellipse short)"
        )

    def size_suffix(self) -> str | None:
        """Paper-style sentence for appending to a radiology report."""
        long_cm = self.best_long_cm
        short_cm = self.best_short_cm
        if long_cm is None or short_cm is None:
            return None
        return SIZE_SENTENCE.format(long=round(long_cm, 2), short=round(short_cm, 2))


def size_to_dict(size: NoduleSize | None) -> dict:
    """Flat dict for JSONL / production_infer rows."""
    if size is None:
        return {
            "long_diameter_cm": None,
            "short_diameter_cm": None,
            "long_diameter_px": None,
            "short_diameter_px": None,
            "ellipse_long_px": None,
            "ellipse_short_px": None,
            "area_px": None,
            "pixel_spacing_cm": None,
            "size_suffix": None,
        }
    long_cm = (
        round(size.best_long_cm, 2) if size.best_long_cm is not None else None
    )
    short_cm = (
        round(size.best_short_cm, 2) if size.best_short_cm is not None else None
    )
    return {
        "long_diameter_cm": long_cm,
        "short_diameter_cm": short_cm,
        "long_diameter_px": round(size.best_long_px, 2),
        "short_diameter_px": round(size.best_short_px, 2),
        "ellipse_long_px": round(size.ellipse_long_px, 2),
        "ellipse_short_px": round(size.ellipse_short_px, 2),
        "area_px": int(size.area_px),
        "pixel_spacing_cm": size.pixel_spacing_cm,
        "size_suffix": size.size_suffix(),
    }


# ── Low-level helpers ───────────────────────────────────────────────────

def _load_mask(mask_source) -> np.ndarray:
    """Return boolean 2-D array (True = nodule pixel)."""
    if isinstance(mask_source, (str, Path)):
        return np.array(Image.open(mask_source).convert("L")) > 127
    arr = np.asarray(mask_source)
    return arr > 127 if arr.dtype != bool else arr.copy()


def _largest_component(mask: np.ndarray) -> np.ndarray:
    """Return a mask containing only the largest 4-connected component."""
    labeled, _ = ndlabel(mask)
    if labeled.max() == 0:
        return mask
    counts = np.bincount(labeled.ravel())
    counts[0] = 0  # ignore background
    return labeled == counts.argmax()


def _caliper(points: np.ndarray) -> tuple[float, float]:
    """Return (long_px, short_px) using convex hull + brute-force O(h²).

    Parameters
    ----------
    points : (N, 2) float array of (row, col) coordinates.
    """
    if len(points) < 2:
        return 0.0, 0.0

    # Convex hull for efficiency (hull vertices only)
    try:
        hull = ConvexHull(points)
        hull_pts = points[hull.vertices]
    except QhullError:
        hull_pts = points  # collinear or tiny; use all points

    n = len(hull_pts)
    max_dist = 0.0
    best_i, best_j = 0, min(1, n - 1)

    for i in range(n):
        for j in range(i + 1, n):
            d = float(np.linalg.norm(hull_pts[i] - hull_pts[j]))
            if d > max_dist:
                max_dist = d
                best_i, best_j = i, j

    # Long-axis unit vector
    long_vec = hull_pts[best_j] - hull_pts[best_i]
    norm = np.linalg.norm(long_vec)
    if norm < 1e-9:
        return max_dist, 0.0
    long_unit = long_vec / norm

    # Perpendicular direction → project hull points → span = short diameter
    perp = np.array([-long_unit[1], long_unit[0]])
    projs = hull_pts @ perp
    short_dist = float(projs.max() - projs.min())

    return max_dist, short_dist


def _ellipse_axes(points: np.ndarray) -> tuple[float, float]:
    """Return (major_px, minor_px) of the equivalent PCA ellipse.

    Follows skimage.regionprops convention:
        major_axis_length = 4 * sqrt(lambda_max)
    where lambda_max is the largest eigenvalue of the normalised
    second-central-moment matrix (covariance of pixel coords).
    """
    if len(points) < 2:
        return 0.0, 0.0
    centered = points - points.mean(axis=0)
    cov = centered.T @ centered / len(centered)
    eigvals = np.linalg.eigvalsh(cov)          # ascending order
    eigvals = np.clip(eigvals, 0, None)        # guard numerical noise
    major = float(4.0 * np.sqrt(eigvals[-1]))
    minor = float(4.0 * np.sqrt(eigvals[-2]))
    return major, minor


# ── Public API ─────────────────────────────────────────────────────────

def measure_nodule(
    mask_source,
    pixel_spacing_cm: float | None = None,
    use_largest_component: bool = True,
) -> NoduleSize | None:
    """Measure the long and short diameter of the nodule in a binary mask.

    Parameters
    ----------
    mask_source : str | Path | ndarray
        Binary mask (white = nodule). File path or boolean/uint8 array.
    pixel_spacing_cm : float | None
        Physical size of one pixel in centimetres. If None, the cm fields
        in the returned NoduleSize will be None.
    use_largest_component : bool
        If True (default), only the largest connected component is measured.
        This removes scattered vessel pixels that would inflate the caliper
        distance across multiple disconnected blobs.

    Returns
    -------
    NoduleSize or None if the mask has no non-zero pixels.
    """
    mask = _load_mask(mask_source)

    if use_largest_component:
        mask = _largest_component(mask)

    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None

    points = np.column_stack([ys.astype(float), xs.astype(float)])

    long_px, short_px         = _caliper(points)
    ellipse_long, ellipse_short = _ellipse_axes(points)

    s = pixel_spacing_cm
    return NoduleSize(
        long_px          = long_px,
        short_px         = short_px,
        ellipse_long_px  = ellipse_long,
        ellipse_short_px = ellipse_short,
        area_px          = int(mask.sum()),
        long_cm          = long_px   * s if s else None,
        short_cm         = short_px  * s if s else None,
        ellipse_long_cm  = ellipse_long  * s if s else None,
        ellipse_short_cm = ellipse_short * s if s else None,
        pixel_spacing_cm = s,
    )


class NoduleMeasurer:
    """Stateful measurer with a calibrated pixel spacing.

    Usage::

        m = NoduleMeasurer()
        m.calibrate(
            "shenzhen_processed/lung_reports_with_size.jsonl",
            "shenzhen_processed/masks",
        )
        print(m.measure("shenzhen_processed/masks/P012345.png"))
    """

    def __init__(self, pixel_spacing_cm: float | None = None):
        self.pixel_spacing_cm = pixel_spacing_cm

    def measure(
        self,
        mask_source,
        use_largest_component: bool = True,
    ) -> NoduleSize | None:
        return measure_nodule(
            mask_source,
            self.pixel_spacing_cm,
            use_largest_component=use_largest_component,
        )

    def calibrate(
        self,
        jsonl_path: str | Path,
        masks_dir: str | Path,
        method: str = "caliper",
        verbose: bool = True,
    ) -> float:
        """Fit pixel spacing from GT long-diameter annotations.

        Fits the origin-constrained model:
            GT_long_cm  =  slope × measured_long_px

        Parameters
        ----------
        method : "caliper" | "ellipse"
            Which pixel measurement to regress against GT.
        """
        masks_dir = Path(masks_dir)
        gt_vals, px_vals = [], []
        skipped = 0

        with open(jsonl_path) as f:
            for line in f:
                r = json.loads(line)
                mask_path = masks_dir / r["image"]
                if not mask_path.exists():
                    skipped += 1
                    continue
                gt_cm = r.get("long_diameter_cm")
                if gt_cm is None:
                    skipped += 1
                    continue
                size = measure_nodule(mask_path, use_largest_component=True)
                if size is None:
                    skipped += 1
                    continue
                px = size.long_px if method == "caliper" else size.ellipse_long_px
                if px < 1:
                    skipped += 1
                    continue
                gt_vals.append(float(gt_cm))
                px_vals.append(float(px))

        if len(gt_vals) < 10:
            raise RuntimeError(f"Too few samples ({len(gt_vals)}) for calibration.")

        gt_arr = np.array(gt_vals)
        px_arr = np.array(px_vals)

        # Origin-constrained least squares: slope = Σ(gt·px) / Σ(px²)
        slope = float((gt_arr * px_arr).sum() / (px_arr ** 2).sum())
        residuals = gt_arr - slope * px_arr
        ss_res = float((residuals ** 2).sum())
        ss_tot = float(((gt_arr - gt_arr.mean()) ** 2).sum())
        r2  = 1.0 - ss_res / ss_tot
        mae = float(np.abs(residuals).mean())

        self.pixel_spacing_cm = slope

        if verbose:
            print(f"Calibration ({method}, {len(gt_arr)} samples, {skipped} skipped)")
            print(f"  Pixel spacing : {slope:.5f} cm/px  ({slope*10:.3f} mm/px)")
            print(f"  R²            : {r2:.4f}")
            print(f"  MAE           : {mae:.4f} cm  ({mae*10:.2f} mm)")

        return slope
