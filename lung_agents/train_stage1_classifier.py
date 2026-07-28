#!/usr/bin/env python3
"""Train the Stage-I balanced label classifier (AIS/MIA/IAC).

Fits on ``lung_train_split.jsonl``, evaluates on ``lung_eval_split.jsonl``,
writes ``lung_agents/models/stage1_label_clf.joblib``.

Example::

    python -m lung_agents.train_stage1_classifier
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from lung_agents.labels import CN_TO_LABEL, normalize_label
from lung_agents.scaffold import (
    parse_absences,
    parse_density_from_text,
    parse_soft_signs,
    probe_mask_solid_core,
)
from lung_agents.stage1_classifier import DEFAULT_MODEL_PATH, feature_vector


def _load_gt(path: Path) -> dict[str, str]:
    df = pd.read_excel(path)
    out: dict[str, str] = {}
    for _, row in df.iterrows():
        lab = CN_TO_LABEL.get(str(row["class"]).strip()) or normalize_label(
            str(row["class"])
        )
        if lab:
            out[str(row["num"]).strip().lower()] = lab
    return out


def _load_jsonl(
    path: Path, images: Path, masks: Path, gt: dict[str, str]
) -> list[dict]:
    rows: list[dict] = []
    for line in path.open(encoding="utf-8"):
        raw = json.loads(line)
        image_name = raw.get("image")
        if not image_name:
            continue
        case_id = Path(image_name).stem
        lab = gt.get(case_id.lower())
        if not lab:
            continue
        img = images / image_name
        if not img.exists():
            img = images / image_name.lower()
        mask = masks / img.name
        report = raw.get("caption") or ""
        td = parse_density_from_text(report)
        soft = parse_soft_signs(report)
        absences = parse_absences(report)
        _has, frac, _note, st = probe_mask_solid_core(
            img, mask, min_gap=0.0, min_solid_frac=0.0
        )
        rows.append(
            {
                "id": case_id,
                "lab": lab,
                "feats": feature_vector(
                    text_density=td,
                    soft_signs=soft,
                    absences=absences,
                    mask_frac=float(frac or 0.0),
                    mask_gap=float(st.get("gap") or 0.0),
                ),
            }
        )
    return rows


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--train-jsonl",
        default=str(root / "shenzhen_processed/lung_train_split.jsonl"),
    )
    p.add_argument(
        "--eval-jsonl",
        default=str(root / "shenzhen_processed/lung_eval_split.jsonl"),
    )
    p.add_argument("--images", default=str(root / "shenzhen_processed/images"))
    p.add_argument("--masks", default=str(root / "shenzhen_processed/masks"))
    p.add_argument("--gt", default=str(root / "shenzhen_processed/lung_class.xlsx"))
    p.add_argument("--out", default=str(DEFAULT_MODEL_PATH))
    args = p.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, confusion_matrix
    import joblib

    gt = _load_gt(Path(args.gt))
    train = _load_jsonl(
        Path(args.train_jsonl), Path(args.images), Path(args.masks), gt
    )
    test = _load_jsonl(
        Path(args.eval_jsonl), Path(args.images), Path(args.masks), gt
    )
    print("train", len(train), Counter(r["lab"] for r in train))
    print("eval ", len(test), Counter(r["lab"] for r in test))

    Xtr = np.asarray([r["feats"] for r in train], dtype=np.float64)
    ytr = np.asarray([r["lab"] for r in train])
    Xte = np.asarray([r["feats"] for r in test], dtype=np.float64)
    yte = np.asarray([r["lab"] for r in test])

    clf = LogisticRegression(max_iter=3000, class_weight="balanced")
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    print(classification_report(yte, pred, labels=["AIS", "MIA", "IAC"], digits=3))
    print(confusion_matrix(yte, pred, labels=["AIS", "MIA", "IAC"]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "name": "logreg_balanced", "feature_version": 1}, out)
    print("wrote", out)


if __name__ == "__main__":
    main()
