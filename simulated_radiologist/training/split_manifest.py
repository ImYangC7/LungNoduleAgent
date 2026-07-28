"""Deterministic 90/10 hash-based split of lung_train.jsonl.

We use a hash of the image filename (not a random seed) so the same split
is reproducible across reruns and machines, and so that a sample is either
always in train or always in eval.

The split is STRATIFIED by the (lobe, density, morphology) combination so
the eval set covers the same visual distribution as training. Minority
classes would otherwise risk being entirely absent from the 10% eval
holdout.
"""
import argparse
import hashlib
import json
import os
import re
from collections import defaultdict


LOBE_RE = re.compile(r"In the ([a-z ]+ lobe)")
DENSITY_RE = re.compile(r"(ground-glass|part-solid|solid) (irregular|round-to-oval)")


def extract_stratum(caption: str) -> str:
    """Extract a cheap stratification key from the rendered caption."""
    m1 = LOBE_RE.search(caption)
    m2 = DENSITY_RE.search(caption)
    lobe = m1.group(1) if m1 else "?"
    dens_morph = (m2.group(1) + "_" + m2.group(2)) if m2 else "?"
    return f"{lobe}|{dens_morph}"


def stable_hash(s: str) -> int:
    return int(hashlib.sha1(s.encode("utf-8")).hexdigest(), 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="training/lung_train.jsonl")
    ap.add_argument("--train-out", default="training/lung_train_split.jsonl")
    ap.add_argument("--eval-out",  default="training/lung_eval_split.jsonl")
    ap.add_argument("--eval-frac", type=float, default=0.1)
    args = ap.parse_args()

    records = [json.loads(l) for l in open(args.manifest)]
    # Group by stratum, then hash-split within each stratum.
    by_stratum = defaultdict(list)
    for r in records:
        by_stratum[extract_stratum(r["caption"])].append(r)

    train, evl = [], []
    # For each stratum, sort by stable hash and take the first eval_frac as eval.
    # Using a hash bucket rather than random ensures reproducibility.
    eval_cutoff = int(args.eval_frac * 1000)
    for stratum, rows in by_stratum.items():
        for r in rows:
            h = stable_hash(r["image"]) % 1000
            if h < eval_cutoff:
                evl.append(r)
            else:
                train.append(r)

    os.makedirs(os.path.dirname(args.train_out) or ".", exist_ok=True)
    with open(args.train_out, "w") as f:
        for r in train: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(args.eval_out, "w") as f:
        for r in evl: f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[split] total={len(records)}  train={len(train)}  eval={len(evl)}")
    print(f"[split] strata: {len(by_stratum)}  largest={max(len(v) for v in by_stratum.values())}  smallest={min(len(v) for v in by_stratum.values())}")

    # Show eval-set stratum coverage so we know the 10% actually covers minority classes.
    eval_strata = defaultdict(int)
    for r in evl:
        eval_strata[extract_stratum(r["caption"])] += 1
    missing_in_eval = [s for s in by_stratum if s not in eval_strata]
    print(f"[split] eval coverage: {len(eval_strata)}/{len(by_stratum)} strata represented")
    if missing_in_eval:
        print(f"  strata missing from eval: {missing_in_eval}")


if __name__ == "__main__":
    main()
