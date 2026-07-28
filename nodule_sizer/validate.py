"""Validate nodule size measurements against GT annotations.

Runs calibration (pixel spacing fit) for both caliper and ellipse methods,
then reports per-sample accuracy on all 1548 samples.

Usage (from LungNoduleAgent/ root):
    python nodule_sizer/validate.py
    python nodule_sizer/validate.py --plot        # save scatter PNG
    python nodule_sizer/validate.py --limit 200   # quick test
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl",     default=str(ROOT / "lung_agents/lung_reports_with_size.jsonl"))
    ap.add_argument("--masks-dir", default=str(ROOT / "shenzhen_processed/masks"))
    ap.add_argument("--plot",      action="store_true")
    ap.add_argument("--out-plot",  default="nodule_sizer/calibration_scatter.png")
    ap.add_argument("--limit",     type=int, default=None)
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT))
    from nodule_sizer.measure import NoduleMeasurer, measure_nodule

    print("=" * 62)
    print("Calibrate caliper method (largest connected component) …")
    m_cal = NoduleMeasurer()
    m_cal.calibrate(args.jsonl, args.masks_dir, method="caliper", verbose=True)

    print("\nCalibrate ellipse method …")
    m_ell = NoduleMeasurer()
    m_ell.calibrate(args.jsonl, args.masks_dir, method="ellipse", verbose=True)

    print("\n" + "=" * 62)
    print("Per-sample comparison (caliper method) …")

    records = []
    with open(args.jsonl) as f:
        lines = list(f)
    if args.limit:
        lines = lines[: args.limit]

    masks_dir = Path(args.masks_dir)
    for line in lines:
        r = json.loads(line)
        mask_path = masks_dir / r["image"]
        if not mask_path.exists():
            continue
        gt_long  = r.get("long_diameter_cm")
        gt_short = r.get("short_diameter_cm")
        if gt_long is None:
            continue
        size_cal = measure_nodule(mask_path, m_cal.pixel_spacing_cm, use_largest_component=True)
        size_ell = measure_nodule(mask_path, m_ell.pixel_spacing_cm, use_largest_component=True)
        if size_cal is None:
            continue
        records.append({
            "image":           r["image"],
            "gt_long":         float(gt_long),
            "gt_short":        float(gt_short) if gt_short else None,
            "cal_long_cm":     size_cal.long_cm,
            "cal_short_cm":    size_cal.short_cm,
            "ell_long_cm":     size_ell.ellipse_long_cm if size_ell else None,
            "ell_short_cm":    size_ell.ellipse_short_cm if size_ell else None,
            "n_components":    _n_components(mask_path),
            "area_px":         size_cal.area_px,
        })

    _report("Caliper  — Long  diameter",
            [r["gt_long"]      for r in records],
            [r["cal_long_cm"]  for r in records])
    _report("Caliper  — Short diameter",
            [r["gt_short"]     for r in records if r["gt_short"]],
            [r["cal_short_cm"] for r in records if r["gt_short"]])
    _report("Ellipse  — Long  diameter",
            [r["gt_long"]      for r in records],
            [r["ell_long_cm"]  for r in records])
    _report("Ellipse  — Short diameter",
            [r["gt_short"]     for r in records if r["gt_short"]],
            [r["ell_short_cm"] for r in records if r["gt_short"]])

    # ── Worst caliper-long errors ───────────────────────────────────────
    gt_l   = np.array([r["gt_long"]     for r in records])
    pred_l = np.array([r["cal_long_cm"] for r in records])
    err_l  = pred_l - gt_l
    worst  = np.argsort(np.abs(err_l))[-12:][::-1]
    print("\nTop-12 worst caliper-long errors (after largest-component filter):")
    print(f"  {'Image':<22}  {'GT':>5}  {'Pred':>5}  {'Err':>6}  {'Comps':>5}  {'AreaPx':>7}")
    for i in worst:
        rr = records[i]
        print(f"  {rr['image']:<22}  {rr['gt_long']:>5.2f}  {rr['cal_long_cm']:>5.2f}"
              f"  {err_l[i]:>+6.2f}  {rr['n_components']:>5}  {rr['area_px']:>7}")

    if args.plot:
        _scatter(records, m_cal.pixel_spacing_cm, args.out_plot)
        print(f"\nScatter saved → {args.out_plot}")


def _n_components(mask_path: Path) -> int:
    from scipy.ndimage import label as ndlabel
    import numpy as np
    from PIL import Image
    mask = np.array(Image.open(mask_path).convert("L")) > 127
    _, n = ndlabel(mask)
    return n


def _report(title: str, gt_list, pred_list) -> None:
    gt   = np.array([g for g in gt_list   if g is not None], dtype=float)
    pred = np.array([p for p in pred_list if p is not None], dtype=float)
    # keep only pairs where both exist
    mask = np.isfinite(gt) & np.isfinite(pred)
    gt, pred = gt[mask], pred[mask]
    if len(gt) == 0:
        return
    err  = pred - gt
    corr = float(np.corrcoef(gt, pred)[0, 1])
    ss_res = float(((gt - pred) ** 2).sum())
    ss_tot = float(((gt - gt.mean()) ** 2).sum())
    r2   = 1.0 - ss_res / ss_tot
    mae  = float(np.abs(err).mean())
    rmse = float(np.sqrt((err ** 2).mean()))
    bias = float(err.mean())
    print(f"\n{title}  (n={len(gt)})")
    print(f"  Pearson r : {corr:.4f}   R² : {r2:.4f}")
    print(f"  MAE  : {mae:.3f} cm ({mae*10:.1f} mm)   RMSE : {rmse:.3f} cm   Bias : {bias:+.3f} cm")


def _scatter(records, spacing, out_path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; skipping plot.")
        return

    gt_l   = np.array([r["gt_long"]    for r in records])
    pred_l = np.array([r["cal_long_cm"] for r in records])
    gt_s   = np.array([r["gt_short"]    for r in records if r["gt_short"]])
    pred_s = np.array([r["cal_short_cm"] for r in records if r["gt_short"]])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    for ax, gt, pred, lbl in [
        (ax1, gt_l, pred_l, "Long diameter"),
        (ax2, gt_s, pred_s, "Short diameter"),
    ]:
        lo, hi = min(gt.min(), pred.min()), max(gt.max(), pred.max())
        ax.scatter(gt, pred, alpha=0.3, s=10, c="steelblue")
        ax.plot([lo, hi], [lo, hi], "r--", lw=1, label="y=x")
        ax.set_xlabel("GT (cm)")
        ax.set_ylabel("Predicted (cm)")
        ax.set_title(f"{lbl}  spacing={spacing:.4f} cm/px")
        ax.legend(fontsize=8)

    fig.suptitle("Nodule Sizer — Caliper vs GT (largest component)", fontsize=10)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
