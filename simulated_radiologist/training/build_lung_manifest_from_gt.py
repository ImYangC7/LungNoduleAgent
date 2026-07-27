"""生成gt
Build a finetuning manifest from shenzhen_processed/tabular_info_eng.xlsx.

The `gt` column is structured by axis but suffers from a few quirks introduced
by the original checkbox UI:

  * Run-together multi-selects with no separator, e.g.
        "Well definedSmooth and sharpAcute angle tapered"
        "LobulationNodule sign"
        "Vascular convergence signPleural indentation"
  * Two schema variants — some rows use the key
        "Bronchial sign Nodule-lung interface:"
    instead of plain "Nodule-lung interface:". Both encode the same set of
    interface descriptors; the prefixed form additionally signals that a
    bronchial sign is present.
  * The Margin field bundles two distinct concepts:
        "Margin: <margin features>, <air bronchogram / cavity status>"
  * 27 rows still contain Chinese in the Lung lobe field (e.g. "右上（小）").
  * `num` column casing is mixed (P/p prefix), while image filenames are all
    uppercase. We resolve filenames case-insensitively.

This script:
  1. Parses each row into a normalized record with controlled-vocabulary fields.
  2. Tokenizes the run-together strings via longest-prefix match against a
     hand-curated vocabulary for each axis.
  3. Renders a structured-prose caption — one paragraph, fixed sentence
     skeleton per axis — that the LLM can learn to imitate.
  4. Writes a JSONL manifest compatible with training/dataset.py.
  5. Prints data-quality diagnostics so you know exactly what was dropped
     and why.

Why structured prose (not bullet points or pure JSON):
  DAM was pretrained to produce free-form descriptions. Asking it to suddenly
  emit JSON would fight its prior. Structured prose gives the model a fixed
  template per axis (so the loss has a clear target) while staying close to
  the kind of text DAM already knows how to generate.
"""

import argparse
import json
import os
import re
from collections import Counter
from typing import List, Tuple

import pandas as pd


# ----------------------------- vocabularies -----------------------------
# Order matters for tokenize_runon: it greedy-matches longest-first, so
# "Smooth and sharp" must be tried before any single-word prefix that might
# accidentally collide. Sorting by length is done at runtime.

MARGIN_VOCAB = [
    "No margin features",
    "Lobulation",
    "Nodule sign",
]

AIR_CAVITY_VOCAB = [
    "No air bronchogram or cavity",
    "Air bronchogram",
    "Calcification",
    "Cavity",
]

INTERFACE_VOCAB = [
    "Acute angle tapered",
    "Smooth and sharp",
    "Well defined",
    "Spiculation",
    "Fibrous cord",
]

ADJACENT_VOCAB = [
    "Vascular convergence sign",
    "Pleural indentation",
    "None",
]

LOBE_MAP = {
    "right upper": "right upper lobe",
    "right middle": "right middle lobe",
    "right lower": "right lower lobe",
    "left upper": "left upper lobe",
    "left lower": "left lower lobe",
}

# Chinese leftover values found in the `Lung lobe` field. The (小/中/大)
# size annotations are redundant — we already have exact long/short diameter
# measurements — so they all collapse to the canonical English lobe label.
# `坐上` is a typo of `左上` ("坐" and "左" are visually similar in Chinese),
# confirmed by context (part-solid irregular nodule, consistent with the
# distribution of left-upper-lobe cases in the rest of the dataset).
LOBE_ZH_TO_EN = {
    "右上（小）": "right upper",
    "右上（中）": "right upper",
    "右上（大）": "right upper",
    "右肺上叶": "right upper",
    "左上（小）": "left upper",
    "左上（大）": "left upper",
    "坐上":       "left upper",   # typo for 左上
    "右下（小）": "right lower",
    "左下（小）": "left lower",
    "左下（大）": "left lower",
}

DENSITY_PROSE = {
    "ground-glass": "ground-glass",
    "part-solid": "part-solid",
    "solid": "solid",
}

MORPHOLOGY_PROSE = {
    "Round or oval": "round-to-oval",
    "Irregular": "irregular",
}


# ----------------------------- parser -----------------------------

def tokenize_runon(s: str, vocab: List[str]) -> Tuple[List[str], str]:
    """Greedy longest-prefix tokenization. Returns (tokens, leftover)."""
    s = (s or "").strip().strip(",.")
    tokens = []
    vocab_sorted = sorted(vocab, key=len, reverse=True)
    while s:
        for v in vocab_sorted:
            if s.startswith(v):
                tokens.append(v)
                s = s[len(v):].lstrip(" ,.")
                break
        else:
            # nothing matched at the current position → return remainder
            return tokens, s
    return tokens, ""


def parse_gt(text: str) -> dict:
    out = {"_leftover": {}}

    m = re.search(r"Lung lobe:\s*([^,]+?)\s*,", text)
    lobe_raw = m.group(1).strip() if m else None
    # Translate any leftover Chinese lobe label to canonical English.
    out["lobe"] = LOBE_ZH_TO_EN.get(lobe_raw, lobe_raw)

    m = re.search(r"Density:\s*([^,]+?)\s*,", text)
    out["density"] = m.group(1).strip() if m else None

    m = re.search(
        r"long diameter:\s*([\d.]+)\s*cm,\s*short diameter:\s*([\d.]+)\s*cm",
        text,
    )
    if m:
        out["long_cm"] = float(m.group(1))
        out["short_cm"] = float(m.group(2))
    else:
        out["long_cm"] = out["short_cm"] = None

    m = re.search(r"Morphology:\s*([^,]+?)(?:,|$)", text)
    out["morphology"] = m.group(1).strip() if m else None

    # Margin chunk: from "Margin:" up to the next top-level key. The leading
    # comma is optional because some rows separate fields with just whitespace.
    m = re.search(
        r"Margin:\s*(.+?)(?:,?\s+(?:Bronchial sign\s+)?Nodule-lung interface:|$)",
        text, re.S,
    )
    margin_chunk = m.group(1).strip() if m else ""
    # The chunk is "<margin features>, <air/cavity status>" (one comma split,
    # but tolerate extra commas because vocabs are matched by longest prefix
    # anyway).
    parts = [p.strip() for p in margin_chunk.split(",", 1)]
    margin_features_raw = parts[0] if len(parts) >= 1 else ""
    air_cavity_raw = parts[1] if len(parts) >= 2 else ""

    out["margin_features"], left1 = tokenize_runon(margin_features_raw, MARGIN_VOCAB)
    out["air_cavity"], left2 = tokenize_runon(air_cavity_raw, AIR_CAVITY_VOCAB)
    if left1: out["_leftover"]["margin"] = left1
    if left2: out["_leftover"]["air_cavity"] = left2

    out["bronchial_sign"] = "Bronchial sign Nodule-lung interface" in text

    m = re.search(
        r"(?:Bronchial sign\s+)?Nodule-lung interface:\s*(.*?)(?:,?\s+Adjacent changes:|$)",
        text, re.S,
    )
    interface_raw = m.group(1).strip() if m else ""
    out["interface"], left3 = tokenize_runon(interface_raw, INTERFACE_VOCAB)
    if left3: out["_leftover"]["interface"] = left3

    m = re.search(r"Adjacent changes:\s*(.+?)$", text, re.S)
    adjacent_raw = m.group(1).strip() if m else ""
    out["adjacent"], left4 = tokenize_runon(adjacent_raw, ADJACENT_VOCAB)
    if left4: out["_leftover"]["adjacent"] = left4

    return out


# ----------------------------- caption renderer -----------------------------

def _join_and(items):
    """Oxford-style list join: ['a','b','c'] → 'a, b, and c'."""
    if not items: return ""
    if len(items) == 1: return items[0]
    if len(items) == 2: return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def render_caption(p: dict) -> str:
    sentences = []

    # Sentence 1: location + density + morphology.
    # NB: Nodule size (long × short diameter) is intentionally NOT included.
    # The model can't reliably regress absolute mm-level measurements from a
    # cropped patch — those require knowing the original CT pixel spacing —
    # so feeding ground-truth sizes as supervision would teach the model to
    # hallucinate plausible-looking but unverifiable numbers at inference.
    # Density / morphology / margin / interface descriptors are all visually
    # learnable from the focal crop and are kept.
    lobe_prose = LOBE_MAP.get(p["lobe"], p["lobe"])
    density_prose = DENSITY_PROSE.get(p["density"], p["density"])
    morph_prose = MORPHOLOGY_PROSE.get(p["morphology"], (p["morphology"] or "").lower())
    parts = [f"In the {lobe_prose}, there is a"]
    if density_prose: parts.append(density_prose)
    if morph_prose: parts.append(f"{morph_prose} nodule")
    else: parts.append("nodule")
    sentences.append(" ".join(parts) + ".")

    # Sentence 2: margin features
    mf = p["margin_features"]
    if not mf or mf == ["No margin features"]:
        sentences.append("The margin demonstrates no specific features.")
    else:
        descs = []
        if "Lobulation" in mf: descs.append("lobulation")
        if "Nodule sign" in mf: descs.append("a nodule sign")
        joined = " and ".join(descs) if descs else "no specific features"
        sentences.append(f"The margin demonstrates {joined}.")

    # Sentence 3: air bronchogram / cavity / calcification
    ac = p["air_cavity"]
    if not ac or ac == ["No air bronchogram or cavity"]:
        sentences.append("No air bronchogram or cavity is present.")
    else:
        present = []
        if "Air bronchogram" in ac: present.append("an air bronchogram")
        if "Cavity" in ac: present.append("a cavity")
        if "Calcification" in ac: present.append("internal calcification")
        if present:
            verb = "is" if len(present) == 1 else "are"
            sentences.append(f"{(' and '.join(present)).capitalize()} {verb} present.")

    # Optional: bronchial sign (only when the alternate schema flagged it)
    if p.get("bronchial_sign"):
        sentences.append("A bronchial sign is observed.")

    # Sentence 4: interface descriptors. Split into "qualities" (adjectival,
    # follow "is X") and "features" (noun phrases, follow "with X") so the
    # sentence stays grammatical no matter which subset is present:
    #   * qualities only           → "interface is well defined."
    #   * features only            → "interface shows spiculation."
    #   * both                     → "interface is well defined, with spiculation."
    #   * neither                  → omit the sentence entirely.
    iface = p["interface"]
    qualities = []
    if "Well defined" in iface: qualities.append("well defined")
    if "Smooth and sharp" in iface: qualities.append("smooth and sharp")
    features = []
    if "Spiculation" in iface: features.append("spiculation")
    if "Fibrous cord" in iface: features.append("fibrous-cord extension")
    if "Acute angle tapered" in iface: features.append("acute-angle tapered borders")
    # NB: qualities are joined with a comma rather than "and" because
    # "smooth and sharp" already contains "and" — using "X and smooth and
    # sharp" would read awkwardly. Features have no internal "and" so the
    # Oxford joiner is fine there.
    qualities_str = ", ".join(qualities)
    if qualities and features:
        sentences.append(
            f"The nodule-lung interface is {qualities_str}, "
            f"with {_join_and(features)}."
        )
    elif qualities:
        sentences.append(f"The nodule-lung interface is {qualities_str}.")
    elif features:
        sentences.append(f"The nodule-lung interface shows {_join_and(features)}.")

    # Sentence 5: adjacent changes. Subject-verb agreement matters here:
    # one finding → "is observed", two findings → "are observed".
    adj = p["adjacent"]
    if not adj or adj == ["None"]:
        sentences.append("No adjacent changes are noted.")
    else:
        bits = []
        if "Vascular convergence sign" in adj: bits.append("vascular convergence")
        if "Pleural indentation" in adj: bits.append("pleural indentation")
        if len(bits) == 1:
            sentences.append(f"Adjacent {bits[0]} is observed.")
        elif len(bits) >= 2:
            sentences.append(f"Adjacent {' and '.join(bits)} are observed.")

    return " ".join(sentences)


# ----------------------------- driver -----------------------------

DEFAULT_PROMPT = (
    "Prompt: Given a medical image of lung, describe the lung nodule in the masked region.\n"
    "Objective:\n"
    " - Describe the annotated nodule in formal radiological style.\n"
    " - Cover: lobar location, density, morphology, margin features, "
    "air bronchogram or cavity, nodule-lung interface, and any adjacent findings.\n"
    " - Do not include numeric size measurements — they cannot be derived from the cropped patch alone.\n"
    " - Use definitive language; do not speculate; do not introduce findings outside the masked region.\n"
    "Output Format:\n"
    " - A single paragraph of 4-6 sentences."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--xlsx",
        default="/home/gyf/yc/lnagent/shenzhen_processed/tabular_info_eng.xlsx",
    )
    ap.add_argument("--images-dir", default="/home/gyf/yc/lnagent/shenzhen_processed/images")
    ap.add_argument("--out", default="/home/gyf/yc/lnagent/simulated_radiologist/training/lung_train.jsonl")
    ap.add_argument(
        "--inspect-only", action="store_true",
        help="Only print stats and 5 sample captions; do not write the manifest.",
    )
    args = ap.parse_args()

    df = pd.read_excel(args.xlsx)
    print(f"[load] {len(df)} rows from {args.xlsx}")

    # Build a case-insensitive lookup over actual image filenames so we can
    # canonicalize each `num` to its on-disk filename.
    imgs = os.listdir(args.images_dir)
    by_lower = {f.lower(): f for f in imgs}

    out_records = []
    n_no_image = 0
    n_chinese_residual = 0
    n_parse_warn = 0
    leftover_counter = Counter()
    chinese_residual_examples = []
    parse_warn_examples = []

    for _, row in df.iterrows():
        num = str(row["num"]).strip()
        gt = str(row["gt"])

        # Resolve to a real filename, case-insensitive.
        candidate = (num + ".png").lower()
        if candidate not in by_lower:
            n_no_image += 1
            continue
        fname = by_lower[candidate]

        parsed = parse_gt(gt)

        # Drop rows that completely failed to parse the essentials.
        # Size is intentionally NOT required: we don't render it, and at least
        # one row uses a European decimal comma ("2,1 cm") that the float
        # parser rejects.
        if not parsed["lobe"] or not parsed["density"]:
            n_parse_warn += 1
            if len(parse_warn_examples) < 3:
                parse_warn_examples.append((num, gt))
            continue

        # Final Chinese sanity check: if any field still contains CJK after
        # lobe translation, the row has Chinese in an unexpected place.
        residual = "".join([
            parsed["lobe"] or "",
            parsed["density"] or "",
            parsed["morphology"] or "",
            " ".join(parsed["margin_features"] + parsed["air_cavity"]
                     + parsed["interface"] + parsed["adjacent"]),
        ])
        if re.search(r"[\u4e00-\u9fff]", residual):
            n_chinese_residual += 1
            if len(chinese_residual_examples) < 5:
                chinese_residual_examples.append((num, residual))
            continue

        # Track leftover (unrecognized vocab) for diagnostics, but keep the
        # row — the renderer simply omits unknown descriptors.
        if parsed["_leftover"]:
            for k, v in parsed["_leftover"].items():
                leftover_counter[(k, v)] += 1

        caption = render_caption(parsed)
        out_records.append({
            "image": fname,
            "mask": fname,
            "caption": caption,
            "prompt": DEFAULT_PROMPT,
        })

    # Diagnostics
    print()
    print("=" * 60)
    print("data quality summary")
    print("=" * 60)
    print(f"  total rows in xlsx               : {len(df)}")
    print(f"  dropped: image not found         : {n_no_image}")
    print(f"  dropped: chinese in unknown field: {n_chinese_residual}")
    print(f"  dropped: parse failure           : {n_parse_warn}")
    print(f"  → kept                           : {len(out_records)}")
    if chinese_residual_examples:
        print()
        print("  ⚠ rows with un-translated Chinese fragments:")
        for num, frag in chinese_residual_examples:
            print(f"    {num}: {frag!r}")
    if parse_warn_examples:
        print()
        print("  ⚠ rows that failed essential-field parse:")
        for num, gt in parse_warn_examples:
            print(f"    {num}: {gt[:140]}...")
    if leftover_counter:
        print()
        print("  unrecognized vocab fragments (kept rows, omitted from caption):")
        for (k, v), c in leftover_counter.most_common(10):
            print(f"    [{k}] {c:4d}× {v!r}")

    # Show 5 sample captions across the keep set
    print()
    print("=" * 60)
    print("sample captions")
    print("=" * 60)
    step = max(1, len(out_records) // 5)
    for r in out_records[::step][:5]:
        print(f"\n  image: {r['image']}")
        print(f"  caption: {r['caption']}")

    if args.inspect_only:
        return

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for r in out_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print()
    print(f"[write] {len(out_records)} records → {args.out}")


if __name__ == "__main__":
    main()
