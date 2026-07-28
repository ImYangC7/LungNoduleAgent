"""Rewrite the legacy hash split: redirects to COCO-aligned splits.

The canonical splitter is ``split_manifest_from_coco.py``. Downstream stages
(DAM, lung_agents) must share ``{shenzhen,beida}_coco`` train/val/test.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(
        description=(
            "DEPRECATED hash split. Use split_manifest_from_coco.py instead. "
            "This wrapper forwards to the COCO-aligned splitter when "
            "--coco-dir is provided."
        )
    )
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--coco-dir", required=True,
                    help="Path to shenzhen_coco/ or beida_coco/.")
    ap.add_argument("--train-out", default=None)
    ap.add_argument("--val-out", default=None)
    ap.add_argument("--eval-out", default=None)
    ap.add_argument("--also-copy-to", default=None)
    ap.add_argument("--keep-val-file", action="store_true")
    # Accept old flags so existing commands fail with a clear message.
    ap.add_argument("--eval-frac", type=float, default=None)
    args = ap.parse_args()

    if args.eval_frac is not None:
        print(
            "[warn] --eval-frac is ignored; stage-2 uses COCO "
            "(train∪val) for train and instances_test.json for eval",
            file=sys.stderr,
        )

    from split_manifest_from_coco import main as coco_main

    argv = [
        "--manifest", args.manifest,
        "--coco-dir", args.coco_dir,
    ]
    if args.train_out:
        argv += ["--train-out", args.train_out]
    if args.val_out:
        argv += ["--val-out", args.val_out]
    if args.eval_out:
        argv += ["--eval-out", args.eval_out]
    if args.also_copy_to:
        argv += ["--also-copy-to", args.also_copy_to]
    if args.keep_val_file:
        argv += ["--keep-val-file"]

    sys.argv = [str(Path(__file__).with_name("split_manifest_from_coco.py")), *argv]
    coco_main()


if __name__ == "__main__":
    main()
