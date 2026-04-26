"""CLI entry point for the LungNoduleAgent pipeline.

Single case:  python main.py --config config.yaml --case-id P001 --image P001.png --mask P001.png
Batch JSONL:  python main.py --config config.yaml --jsonl cases.jsonl [--limit N] [--run-name NAME]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="lungnoduleagent",
        description="Full lung-nodule diagnostic pipeline: CT image → AIS/MIA/IAC",
    )
    p.add_argument("--config", required=True,
                   help="Path to config.yaml (see config.example.yaml)")

    # — single-case arguments —
    g = p.add_argument_group("single case")
    g.add_argument("--case-id",  default=None)
    g.add_argument("--image",    default=None, dest="image_path")
    g.add_argument("--mask",     default=None, dest="mask_path")
    g.add_argument("--report",   default=None, help="Pre-generated report text")
    g.add_argument("--gt-label", default=None, help="Ground-truth label for evaluation")

    # — batch arguments —
    g = p.add_argument_group("batch")
    g.add_argument("--jsonl",    default=None, help="JSONL file with cases")
    g.add_argument("--limit",    type=int,  default=None)
    g.add_argument("--concurrency", type=int, default=None)

    # — output —
    p.add_argument("--out-dir",   default=None)
    p.add_argument("--run-name",  default=time.strftime("run_%Y%m%d_%H%M%S"))
    p.add_argument("--verbose",   action="store_true")

    return p.parse_args()


def main() -> None:
    args = _parse()

    import logging
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    # Add LungNoduleAgent's parent to sys.path so the package is importable
    # by its directory name regardless of how the cwd is set.
    _pkg_parent = str(Path(__file__).resolve().parent.parent)
    if _pkg_parent not in sys.path:
        sys.path.insert(0, _pkg_parent)

    from LungNoduleAgent.config import PipelineConfig
    from LungNoduleAgent.pipeline import LungNodulePipeline

    cfg = PipelineConfig.load(args.config)
    if args.concurrency:
        cfg.concurrency = args.concurrency
    if args.verbose:
        cfg.verbose = True

    pipeline = LungNodulePipeline(cfg)
    run_dir = Path(args.out_dir or cfg.output_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {run_dir}")

    # ── single case ───────────────────────────────────────────────────────
    if args.image_path:
        result = pipeline.run(
            case_id    = args.case_id or Path(args.image_path).stem,
            image_path = args.image_path,
            mask_path  = args.mask_path,
            report     = args.report,
            gt_label   = args.gt_label,
        )
        trace_path = pipeline.save_result(result, run_dir)
        _print_result(result)
        print(f"\nTrace saved → {trace_path}")
        return

    # ── batch from JSONL ──────────────────────────────────────────────────
    if not args.jsonl:
        print("Provide --image or --jsonl.", file=sys.stderr)
        sys.exit(1)

    cases = _load_jsonl(args.jsonl, args.limit)
    print(f"Cases to run: {len(cases)}")

    results = asyncio.run(
        pipeline.run_batch_async(cases, concurrency=cfg.concurrency)
    )

    # Persist traces
    for r in results:
        pipeline.save_result(r, run_dir)

    # Final report
    _print_summary(results)
    summary_path = run_dir / "_summary.json"
    _save_summary(results, summary_path)
    print(f"\nSummary → {summary_path}")


# ── helpers ────────────────────────────────────────────────────────────────

def _load_jsonl(path: str, limit: int | None) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            rows.append({
                "case_id":    r.get("case_id") or Path(r.get("image_path", "x")).stem,
                "image_path": r["image_path"],
                "mask_path":  r.get("mask_path"),
                "report":     r.get("report") or r.get("caption"),
                "gt_label":   r.get("gt_label") or r.get("label"),
            })
            if limit and len(rows) >= limit:
                break
    return rows


def _print_result(r) -> None:
    print(f"\n{'='*50}")
    print(f"  Case      : {r.case_id}")
    print(f"  Diagnosis : {r.diagnosis or '(none)'}")
    if r.gt_label:
        marker = "✓" if r.is_correct else "✗"
        print(f"  GT label  : {r.gt_label}  {marker}")
    if r.long_diameter_cm:
        print(f"  Size      : {r.long_diameter_cm:.2f} × {r.short_diameter_cm:.2f} cm")
    if r.errors:
        print(f"  Errors    : {r.errors}")
    print(f"{'='*50}")


def _print_summary(results) -> None:
    ALL_LABELS = ("AIS", "MIA", "IAC")
    total = len(results)
    gt_results = [r for r in results if r.gt_label]
    correct = sum(1 for r in gt_results if r.is_correct)
    by_class: dict[str, Counter] = defaultdict(Counter)
    confusion: dict[str, Counter] = defaultdict(Counter)
    for r in gt_results:
        by_class[r.gt_label]["total"] += 1
        confusion[r.gt_label][r.diagnosis or "NONE"] += 1
        if r.is_correct:
            by_class[r.gt_label]["correct"] += 1

    print(f"\n{'='*60}")
    print("  FINAL REPORT")
    print(f"{'='*60}")
    print(f"Total cases      : {total}")
    if gt_results:
        print(f"Overall accuracy : {correct}/{len(gt_results)} = {correct/len(gt_results):.4f}")
        for lbl in ALL_LABELS:
            n = by_class[lbl]["total"]
            c = by_class[lbl]["correct"]
            if n:
                print(f"  {lbl}: {c}/{n} = {c/n:.4f}")
        print("\nConfusion matrix (rows=GT, cols=PRED):")
        print("        " + " ".join(f"{l:>6}" for l in (*ALL_LABELS, "NONE")))
        for gt in ALL_LABELS:
            row = " ".join(f"{confusion[gt].get(p, 0):>6}" for p in (*ALL_LABELS, "NONE"))
            print(f"  {gt:<5} {row}")


def _save_summary(results, path: Path) -> None:
    summary = {
        "total": len(results),
        "results": [r.to_dict() for r in results],
    }
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
