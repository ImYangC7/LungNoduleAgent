"""Paraphrase lung-nodule captions with GPT-4o to break shortcut learning.

Why this exists:
  The vision-ablation diagnostic showed the model was ignoring the image and
  predicting from a memorized prior over caption skeletons. The corpus only
  has ~20 distinct skeletons across 1548 samples, so the LLM can hit
  loss ~0.13 just by memorizing slot-fill marginals — no need to look at the
  image. Diversifying the text side raises the autoregressive entropy of the
  caption distribution and forces the gradient back through mm_projector.

Strategy:
  For each original caption, ask GPT-4o for K paraphrases that:
    1. Preserve EVERY controlled-vocabulary token verbatim. The eval parser
       (evaluate_finetuned.parse_caption) does substring matching against the
       fixed vocabulary, so the model still has to learn the canonical strings.
    2. Vary sentence order, voice (active/passive), connectors, prefatory
       phrasing, and how findings are bundled into sentences.
    3. Stay in formal radiology register and never invent facts.

Output:
  A JSONL where each ORIGINAL record becomes (1 + K) records — the original
  plus K paraphrases — all sharing the same image/mask. Final size for K=4
  on the 1370-sample train split is 6850 records.

Resume / partial-failure handling:
  Outputs are written to a `.partial` file as we go and renamed at the end.
  Each input record is keyed by `image`; on resume we skip records whose key
  already appears in the partial file. This makes long runs interruptible.

Usage:
  export OPENAI_API_KEY=sk-...
  export OPENAI_BASE_URL=https://newapi.deepwisdom.ai/v1
  python training/paraphrase_captions.py \
      --input  training/lung_train_split.jsonl \
      --output training/lung_train_paraphrased.jsonl \
      --k 4 --concurrency 12
"""
import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# ---------------- controlled vocabulary (must match evaluate_finetuned) ----------------

LOBES = ["right upper lobe", "right middle lobe", "right lower lobe",
         "left upper lobe", "left lower lobe"]
DENSITIES = ["ground-glass", "part-solid", "solid"]
MORPHS = ["round-to-oval", "irregular"]
MARGIN_POS = ["lobulation", "nodule sign"]
AIR_CAV = ["air bronchogram", "cavity", "calcification"]
INTERFACE = ["well defined", "smooth and sharp", "spiculation",
             "fibrous-cord", "acute-angle tapered"]
ADJACENT = ["vascular convergence", "pleural indentation"]


# GPT-4o reliably substitutes synonyms for the negation phrases and the
# "bronchial sign" sentence even when explicitly told not to. Rather than
# fighting it with prompt engineering, we normalize common rewrites back to
# the canonical form before validation. This keeps the parser-relevant
# substrings present for downstream evaluation while letting the rest of the
# sentence vary freely.
NORMALIZATION_RULES = [
    # "neither A nor B is/was present/noted/etc"  →  canonical
    (re.compile(
        r"neither\s+(?:an?\s+)?air bronchogram\s+nor\s+(?:an?\s+)?cavity\s+"
        r"(?:is|are|was|were)\s+\w+",
        re.IGNORECASE), "no air bronchogram or cavity is present"),
    # "absence of air bronchogram or cavity"
    (re.compile(
        r"(?:there is\s+)?(?:an?\s+)?absence of\s+(?:an?\s+)?air bronchogram\s+(?:or|and)\s+(?:an?\s+)?cavity",
        re.IGNORECASE), "no air bronchogram or cavity is present"),
    # "no signs/evidence of air bronchogram or cavity"
    (re.compile(
        r"no\s+(?:signs?|evidence)\s+of\s+(?:an?\s+)?air bronchogram\s+(?:or|and)\s+(?:an?\s+)?cavity",
        re.IGNORECASE), "no air bronchogram or cavity is present"),
    # "no air bronchogram or cavity {verb}"  — accept any verb form
    (re.compile(
        r"no\s+air bronchogram\s+or\s+cavity\s+(?:is|was|are|were)\s+\w+",
        re.IGNORECASE), "no air bronchogram or cavity is present"),
    # "does/do not display/show/exhibit/contain (an) air bronchogram or (a) cavity"
    (re.compile(
        r"(?:does|do)\s+not\s+(?:display|show|exhibit|contain|reveal|present|have)\s+"
        r"(?:an?\s+)?air bronchogram\s+or\s+(?:an?\s+)?cavity",
        re.IGNORECASE), "no air bronchogram or cavity is present"),
    # "without (an) air bronchogram or (a) cavity"
    (re.compile(
        r"without\s+(?:any\s+)?(?:an?\s+)?air bronchogram\s+or\s+(?:an?\s+)?cavity",
        re.IGNORECASE), "no air bronchogram or cavity is present"),
    # "absence of both (a) air bronchogram and (a) cavity"
    (re.compile(
        r"(?:there is\s+)?(?:an?\s+)?absence of\s+(?:both\s+)?(?:an?\s+)?air bronchogram\s+and\s+(?:an?\s+)?cavity",
        re.IGNORECASE), "no air bronchogram or cavity is present"),
    # "lobulated" → "lobulation" so the parser substring matches
    (re.compile(r"\blobulated\b", re.IGNORECASE), "lobulation"),
    # margin negation: "lacks/lacking (any) specific features/findings"
    (re.compile(
        r"(?:the\s+)?(?:nodule\s+)?margin\s+(?:lacks|is lacking|is devoid of|is without|has no)\s+"
        r"(?:any\s+)?(?:specific\s+)?(?:features|findings|characteristics)",
        re.IGNORECASE), "margin demonstrates no specific features"),
    # "no specific features are noted" (parser only needs "no specific features")
    (re.compile(
        r"no\s+specific\s+(?:features|findings|characteristics)\s+(?:are|is|were|have been)\s+\w+",
        re.IGNORECASE), "no specific features are noted"),
    # "does/do not show any specific features"
    (re.compile(
        r"(?:does|do)\s+not\s+(?:show|display|exhibit|reveal|present|have)\s+"
        r"(?:any\s+)?specific\s+(?:features|findings|characteristics)",
        re.IGNORECASE), "no specific features"),
    # "spiculated" → "spiculation"
    (re.compile(r"\bspiculated\b", re.IGNORECASE), "spiculation"),
    # "spicules" → "spiculation"
    (re.compile(r"\bspicules\b", re.IGNORECASE), "spiculation"),
    # "An air bronchogram or cavity is absent"
    (re.compile(
        r"(?:an?\s+)?air bronchogram\s+or\s+(?:an?\s+)?cavity\s+is\s+absent",
        re.IGNORECASE), "no air bronchogram or cavity is present"),
    # "fibrous cord" / "fibrous-cords" → "fibrous-cord"
    (re.compile(r"\bfibrous[\s-]cords?\b", re.IGNORECASE), "fibrous-cord"),
    # "no findings of (an) air bronchogram or (a) cavity"
    (re.compile(
        r"no\s+(?:findings?|sign|signs|trace|traces|indication|indications)\s+of\s+"
        r"(?:an?\s+)?air bronchogram\s+(?:or|and)\s+(?:an?\s+)?cavity",
        re.IGNORECASE), "no air bronchogram or cavity is present"),
    # "smooth, sharp" / "smooth, well-defined" common reorderings — keep canonical
    (re.compile(r"\bsmooth,?\s+and\s+sharp\b", re.IGNORECASE), "smooth and sharp"),
    (re.compile(r"\bsharp\s+and\s+smooth\b", re.IGNORECASE), "smooth and sharp"),
    # bronchial sign rephrasings → canonical "bronchial sign is observed"
    (re.compile(
        r"(?:a\s+|the\s+)?bronchial sign\s+(?:is|was|can be|has been)\s+\w+",
        re.IGNORECASE), "bronchial sign is observed"),
    # "no adjacent changes are noted" rewrites
    (re.compile(
        r"no\s+adjacent\s+(?:changes|findings|features|alterations)\s+"
        r"(?:are|is|were|have been)\s+\w+",
        re.IGNORECASE), "no adjacent changes are noted"),
    # "margin demonstrates no specific features" rewrites
    (re.compile(
        r"(?:the\s+)?(?:nodule\s+)?margin\s+"
        r"(?:shows|exhibits|displays|demonstrates|reveals|presents with|features)\s+"
        r"no\s+(?:specific\s+)?(?:features|findings|characteristics)",
        re.IGNORECASE), "margin demonstrates no specific features"),
]


def normalize_paraphrase(text: str) -> str:
    """Apply normalization rules to coerce common synonym rewrites back to
    the canonical phrasing the eval parser expects."""
    for pat, repl in NORMALIZATION_RULES:
        text = pat.sub(repl, text)
    return text


def extract_required_tokens(caption: str) -> list[str]:
    """Pull every controlled-vocab phrase that's actually present in the
    original caption. The paraphrase MUST contain each of these as a
    substring, otherwise it changes the medical content.
    """
    c = caption.lower()
    required = []
    # categorical: take the first match
    for lo in LOBES:
        if lo in c:
            required.append(lo); break
    for d in DENSITIES:
        if d in c:
            required.append(d); break
    for m in MORPHS:
        if m in c:
            required.append(m); break
    # set-valued
    for v in MARGIN_POS + AIR_CAV + INTERFACE + ADJACENT:
        if v in c:
            required.append(v)
    # negation phrases — preserve them too if present, since they encode "no X"
    for neg in ["no specific features",
                "no air bronchogram or cavity",
                "no adjacent changes"]:
        if neg in c:
            required.append(neg)
    if "bronchial sign is observed" in c:
        required.append("bronchial sign is observed")
    return required


# ------------------------------- prompting ---------------------------------

SYS_PROMPT = """You rewrite radiology captions about lung nodules.

You will receive ONE caption and a list of REQUIRED PHRASES. Output K paraphrases of the caption.

Hard constraints (failure to obey is unacceptable):
1. Each paraphrase MUST contain every required phrase verbatim (case-insensitive substring match). Do not synonymize them, do not split them, do not pluralize them.
2. Do NOT add any clinical fact that is not in the original caption. Do NOT remove any fact. Do NOT change any value (e.g., do not turn "left lower lobe" into "lower left lobe").
3. Vary across paraphrases: sentence order, active vs passive voice, how sentences are merged or split, connectors, prefatory phrases ("In summary,", "Radiographically,", "On the annotated region,", etc.).
4. Stay in formal radiology register. No bullet points. No headings. No numeric measurements.
5. Each paraphrase is ONE paragraph, 3-6 sentences.

Output format: a JSON object with a single key "paraphrases" whose value is an array of K strings. No extra text."""


def build_user_message(caption: str, required: list[str], k: int) -> str:
    req_block = "\n".join(f"- {r}" for r in required)
    return (f"K = {k}\n\n"
            f"REQUIRED PHRASES (each must appear verbatim in every paraphrase):\n"
            f"{req_block}\n\n"
            f"ORIGINAL CAPTION:\n{caption}")


# ------------------------------- API call ---------------------------------

_client = None
_client_lock = threading.Lock()


def get_client():
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                from openai import OpenAI
                api_key = os.environ.get("OPENAI_API_KEY")
                base_url = os.environ.get("OPENAI_BASE_URL")
                if not api_key:
                    raise SystemExit("OPENAI_API_KEY env var must be set.")
                _client = OpenAI(api_key=api_key, base_url=base_url)
    return _client


def call_with_retry(model: str, caption: str, required: list[str], k: int,
                    max_retries: int = 4) -> list[str]:
    """Returns a list of K paraphrases. Retries on transient failures or on
    paraphrases that fail the required-token check.
    """
    client = get_client()
    user_msg = build_user_message(caption, required, k)

    last_err = None
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYS_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.9,
                response_format={"type": "json_object"},
                max_tokens=1200,
            )
            content = resp.choices[0].message.content
            data = json.loads(content)
            paras = data.get("paraphrases") or []
            if not isinstance(paras, list) or len(paras) < k:
                raise ValueError(f"expected {k} paraphrases, got {len(paras)}")
            # validate token preservation
            cleaned = []
            for p in paras[:k]:
                p_norm = normalize_paraphrase(p)
                pl = p_norm.lower()
                missing = [r for r in required if r.lower() not in pl]
                if missing:
                    raise ValueError(f"missing {missing} | got: {p[:200]}")
                cleaned.append(p_norm.strip())
            return cleaned
        except Exception as e:
            last_err = e
            # Backoff: 1s, 2s, 4s, 8s
            time.sleep(2 ** attempt)
    raise RuntimeError(f"paraphrase failed after {max_retries} attempts: {last_err}")


# ------------------------------- main ---------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--k", type=int, default=4, help="paraphrases per record")
    ap.add_argument("--model", default="gpt-4o")
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None,
                    help="only process first N records (for smoke testing)")
    args = ap.parse_args()

    records = [json.loads(l) for l in open(args.input)]
    if args.limit:
        records = records[: args.limit]
    print(f"[input] {len(records)} records from {args.input}")

    # resume support
    partial_path = args.output + ".partial"
    done_keys = set()
    out_lines = []
    if os.path.exists(partial_path):
        with open(partial_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                out_lines.append(line)
                rec = json.loads(line)
                done_keys.add(rec["image"])
        print(f"[resume] {len(done_keys)} unique images already processed")

    todo = [r for r in records if r["image"] not in done_keys]
    print(f"[todo] {len(todo)} records to paraphrase ({args.k} each = "
          f"{len(todo)*args.k} API outputs)")

    write_lock = threading.Lock()
    out_f = open(partial_path, "a")

    def emit_record(rec_dict):
        line = json.dumps(rec_dict, ensure_ascii=False)
        with write_lock:
            out_f.write(line + "\n")
            out_f.flush()

    fail_count = 0
    success_count = 0
    start_t = time.time()

    def worker(rec):
        required = extract_required_tokens(rec["caption"])
        try:
            paras = call_with_retry(args.model, rec["caption"], required, args.k)
        except Exception as e:
            return rec, None, str(e)
        return rec, paras, None

    with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futures = {ex.submit(worker, r): r for r in todo}
        for i, fut in enumerate(as_completed(futures), start=1):
            rec, paras, err = fut.result()
            if err:
                fail_count += 1
                print(f"  [fail] {rec['image']}: {err}", flush=True)
                continue
            # original
            emit_record(rec)
            # paraphrases
            for p in paras:
                emit_record({**rec, "caption": p})
            success_count += 1
            if i % 25 == 0 or i == len(todo):
                elapsed = time.time() - start_t
                rate = i / elapsed if elapsed else 0
                eta = (len(todo) - i) / rate if rate else 0
                print(f"  [{i}/{len(todo)}]  ok={success_count}  fail={fail_count}  "
                      f"rate={rate:.2f}/s  eta={eta/60:.1f}m", flush=True)

    out_f.close()
    # finalize
    os.replace(partial_path, args.output)
    print(f"\n[done] wrote {args.output}")
    print(f"  successes: {success_count}/{len(todo)}")
    print(f"  failures:  {fail_count}/{len(todo)}")
    n_lines = sum(1 for _ in open(args.output))
    print(f"  total records in output: {n_lines}")


if __name__ == "__main__":
    main()
