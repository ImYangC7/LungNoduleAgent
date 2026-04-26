"""Preprocess raw Chinese radiology corpora into clean GraphRAG chunks.

The Shenzhen lung corpus (``shenzhen_processed/lung.txt``) is a single
long line of UTF-8 Chinese with embedded LaTeX math (e.g.
``$\\le 30\\text{ mm}$``) and a 3-level structural hierarchy expressed
through CJK ordinals (``一、`` / ``1.``). This module:

  1. Normalizes LaTeX math fragments into plain Unicode
     (``≤30 mm``, ``~``, ``%``…).
  2. Splits the text into hierarchical chunks at CJK ordinal boundaries.
  3. Extracts radiology entities (``XX征``, term + parenthesized English /
     abbreviation pairs, the AIS/MIA/IAC class names) into the chunk's
     ``entities`` list — useful both for embedding-side keyword boosting
     and for any future graph layer.

The output is a list of :class:`RetrievedChunk` ready to be written to
``chunks.jsonl`` by :func:`lung_agents.graphrag.index_builder.build_index`.
"""
from __future__ import annotations

import re
from pathlib import Path

from lung_agents.graphrag.retriever import RetrievedChunk


# ── 1. LaTeX normalization ───────────────────────────────────────────

# Order matters — process longer/more specific patterns first.
_LATEX_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    # \text{ ... } → bare content
    (re.compile(r"\\text\{\s*([^}]*?)\s*\}"), r"\1"),
    # Comparison operators
    (re.compile(r"\\le\b"), "≤"),
    (re.compile(r"\\leq\b"), "≤"),
    (re.compile(r"\\ge\b"), "≥"),
    (re.compile(r"\\geq\b"), "≥"),
    (re.compile(r"\\sim\b"), "~"),
    (re.compile(r"\\approx\b"), "≈"),
    (re.compile(r"\\times\b"), "×"),
    (re.compile(r"\\pm\b"), "±"),
    (re.compile(r"\\cdot\b"), "·"),
    # Percent sign — \% → %
    (re.compile(r"\\%"), "%"),
    # Generic backslashed alphabetic command we did not catch — drop the slash
    (re.compile(r"\\([a-zA-Z]+)"), r"\1"),
]

_INLINE_MATH_RE = re.compile(r"\$([^$]+?)\$")


def normalize_latex(text: str) -> str:
    """Replace ``$...$`` math fragments with plain-text equivalents."""

    def _convert(match: re.Match[str]) -> str:
        body = match.group(1)
        for pat, repl in _LATEX_REPLACEMENTS:
            body = pat.sub(repl, body)
        # Collapse stray braces that survived \text removal
        body = body.replace("{", "").replace("}", "")
        # Trim repeated whitespace inside math
        body = re.sub(r"\s+", " ", body).strip()
        return body

    cleaned = _INLINE_MATH_RE.sub(_convert, text)
    # Collapse runs of whitespace introduced by replacements (but keep CJK)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned


# ── 2. Hierarchical splitting ────────────────────────────────────────

# Top-level sections — Chinese ordinals followed by 、 (e.g. "一、 ")
_SECTION_RE = re.compile(r"(?P<marker>[一二三四五六七八九十]、\s*)")
# Subsections — single ASCII digit "1." / "2." / "3." followed by a CJK title.
# Two design constraints:
#   * The trailing CJK lookahead excludes decimals like "0.747" / "1.05mm".
#   * The trailing-digit negative lookahead `(?![0-9])` keeps the digit single,
#     so in mangled text like "0.8693. 部分实性结节" we capture "3." (the real
#     subsection marker) instead of "93." (the AUC's tail digits + marker).
_SUBSECTION_RE = re.compile(r"(?P<marker>[1-9](?![0-9])\.\s*)(?=[\u4e00-\u9fff])")


def _split_by_pattern(text: str, pattern: re.Pattern[str]) -> list[tuple[str, str]]:
    """Split ``text`` at every match of ``pattern``.

    Returns a list of ``(marker, body)`` pairs. The slice **before** the
    first marker is returned with an empty marker so callers can decide
    whether to keep or drop the preamble.
    """
    matches = list(pattern.finditer(text))
    if not matches:
        return [("", text)]
    parts: list[tuple[str, str]] = []
    if matches[0].start() > 0:
        parts.append(("", text[: matches[0].start()].strip()))
    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        marker = m.group("marker").strip()
        body = text[start:end].strip()
        parts.append((marker, body))
    return parts


def _first_title(body: str, max_len: int = 18) -> str:
    """Heuristic CJK title extractor.

    The Shenzhen corpus has zero punctuation between section titles and
    the following body sentence ("肺结节的分类学定义与基础属性在影像学
    评估中..."), so we approximate by:
      * stopping at the first occurrence of any of  ，。；：、(（[【
        ASCII letter, ASCII digit, whitespace
      * hard-capping the result at ``max_len`` characters
    """
    if not body:
        return ""
    # Stop chars: full + half-width comma/period/colon/semicolon, paren-like,
    # ASCII letters/digits, whitespace.
    m = re.match(
        r"[^，。；：、,\.;:()\[\]（）【】《》<>《》\sA-Za-z0-9]+",
        body,
    )
    title = m.group(0) if m else body[:max_len]
    return title[:max_len].strip() or body[:max_len].strip()


# ── 3. Entity extraction ─────────────────────────────────────────────

# ── 3a. CJK entity patterns ──────────────────────────────────────────
# "<Chinese term> (<English/abbr>)" e.g. "肺结节 (Pulmonary Nodule)"
_CJK_TERM_PAREN_RE = re.compile(
    r"([\u4e00-\u9fff]{2,8})\s*[\(（]([A-Za-z][A-Za-z0-9 \-/,，]*?)[\)）]"
)
# "XX征" radiology signs
_CJK_SIGN_RE = re.compile(r"([\u4e00-\u9fff]{1,4}征)")

# ── 3b. English entity patterns ──────────────────────────────────────
# "<Term> (<ABBR>)" e.g. "Adenocarcinoma in situ (AIS)" or
# "minimally invasive adenocarcinoma (MIA)". The trailing token must look
# like a real abbreviation: starts with a letter, may contain digits and
# hyphens (Lung-RADS), no internal whitespace, ≤12 chars. We deliberately
# allow lowercase initials so "pGGN" / "mGGN" / "p53" are captured.
_EN_TERM_PAREN_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9\- ]{2,40}?)\s*\(([A-Za-z][A-Za-z0-9\-]{1,11})\)"
)
# Standalone radiology abbreviations we always want surfaced
_KNOWN_ABBR = (
    "AIS", "MIA", "IAC", "AAH", "PSN", "pGGN", "mGGN", "GGN", "SSN", "SN",
    "SPN", "MPN", "MPNs", "VPI", "STAS", "Lung-RADS", "WHO", "IASLC",
    "ATS", "ERS", "ACR", "AUC", "OR",
)
# English class names worth surfacing as entities even when they appear
# outside a "term (ABBR)" pattern.
_EN_CLASS_NAMES = (
    "atypical adenomatous hyperplasia",
    "adenocarcinoma in situ",
    "minimally invasive adenocarcinoma",
    "invasive adenocarcinoma",
    "lepidic",
    "ground-glass nodule",
    "ground-glass opacity",
    "part-solid nodule",
    "solid nodule",
    "spiculation",
    "lobulation",
    "air bronchogram",
    "pleural retraction",
    "vascular convergence",
    "bronchial cut-off",
    "vacuole sign",
    "pseudocavitation",
    "spread through air spaces",
    "visceral pleural invasion",
    "lymphovascular invasion",
)


def extract_entities(text: str) -> list[str]:
    """Pull a small, deduplicated set of radiology entities from ``text``.

    Handles both Chinese and English source text. The order of returned
    entities reflects the order of first appearance.
    """
    found: list[str] = []
    seen: set[str] = set()

    def _push(entity: str) -> None:
        e = entity.strip().strip(".,;:")
        if e and e.lower() not in seen:
            seen.add(e.lower())
            found.append(e)

    # Chinese "term (English)" pairs
    for m in _CJK_TERM_PAREN_RE.finditer(text):
        cn = m.group(1).strip()
        en = m.group(2).strip()
        _push(cn)
        for piece in re.split(r"[,，/]", en):
            piece = piece.strip()
            if piece:
                _push(piece)
    # Chinese radiology signs
    for m in _CJK_SIGN_RE.finditer(text):
        _push(m.group(1))

    # English "Term (ABBR)" pairs
    for m in _EN_TERM_PAREN_RE.finditer(text):
        term = m.group(1).strip()
        abbr = m.group(2).strip()
        # Skip pairs that are clearly junk (e.g. "Figure (1)")
        if abbr.isdigit():
            continue
        _push(term)
        _push(abbr)

    # Standalone abbreviations we always surface
    for abbr in _KNOWN_ABBR:
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(abbr)}(?![A-Za-z0-9])", text):
            _push(abbr)

    # English class-name vocabulary (case-insensitive substring)
    lower_text = text.lower()
    for term in _EN_CLASS_NAMES:
        if term in lower_text:
            _push(term)

    # Chinese class names
    for cn_class in ("浸润前腺癌", "微浸润腺癌", "浸润性腺癌", "原位腺癌"):
        if cn_class in text:
            _push(cn_class)
    return found


# ── 4. Top-level entry: file → chunks ───────────────────────────────

# A subsection that exceeds this many characters will be split further at
# Chinese-period boundaries so embeddings stay focused.
_SOFT_MAX_CHARS = 800


def _soft_split(body: str, max_chars: int = _SOFT_MAX_CHARS) -> list[str]:
    """Greedy sentence-aware splitter.

    Splits at Chinese ``。`` first, then at ASCII ``. ``/``? ``/``! ``
    boundaries so the same routine handles both languages.
    """
    if len(body) <= max_chars:
        return [body]
    # Combined CJK + ASCII sentence boundary regex
    sentences = [s for s in re.split(r"(?<=。)|(?<=[.!?])\s+", body) if s and s.strip()]
    chunks: list[str] = []
    buf = ""
    for sent in sentences:
        if len(buf) + len(sent) > max_chars and buf:
            chunks.append(buf.strip())
            buf = sent
        else:
            buf += (" " if buf and not buf.endswith("\n") else "") + sent
    if buf.strip():
        chunks.append(buf.strip())
    return chunks


# ── 5. Markdown heading splitter ─────────────────────────────────────

_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$", re.MULTILINE)


def _looks_like_markdown(text: str) -> bool:
    """Heuristic: at least two distinct ATX headings on their own lines."""
    matches = _MD_HEADING_RE.findall(text)
    return len(matches) >= 2


def _preprocess_markdown(
    raw: str,
    source: str,
    doc_id: str,
) -> list[RetrievedChunk]:
    """Hierarchical splitter for ATX-headed markdown.

    Strategy:
      * H1 (``# ``) is the document title — captured only as metadata, not
        as its own chunk (it would just be a redundant restatement).
      * Each H2 (``## ``) becomes a section. If an H2 has H3 (``### ``)
        children, each H3 becomes its own chunk and the H2 preamble (the
        text between the H2 line and the first H3) is folded into the
        first child as context.
      * If an H2 has no H3 children, the whole H2 body becomes one chunk.
      * Bodies longer than ``_SOFT_MAX_CHARS`` are soft-split sentence-wise.
      * H4 (``#### ``) is treated as inline emphasis inside the parent H3
        body — not split into a separate chunk.
    """
    lines = raw.split("\n")
    headings: list[tuple[int, int, str]] = []  # (line_idx, level, title)
    for i, line in enumerate(lines):
        m = _MD_HEADING_RE.match(line)
        if m:
            headings.append((i, len(m.group(1)), m.group(2).strip()))

    if not headings:
        return []

    # Doc title = first H1, else first heading
    doc_title = next(
        (title for _, lvl, title in headings if lvl == 1),
        headings[0][2],
    )

    def _body_between(start_line: int, end_line: int) -> str:
        return "\n".join(lines[start_line:end_line]).strip()

    # Build a flat list of (level, title, start_line, end_line)
    spans: list[tuple[int, str, int, int]] = []
    for idx, (line_idx, level, title) in enumerate(headings):
        next_line = (
            headings[idx + 1][0] if idx + 1 < len(headings) else len(lines)
        )
        spans.append((level, title, line_idx + 1, next_line))

    chunks: list[RetrievedChunk] = []
    current_h2: tuple[str, str] | None = None  # (title, marker)
    sec_idx = 0
    sub_idx = 0

    # Walk spans in order; emit chunks at H3-or-deeper boundaries.
    i = 0
    while i < len(spans):
        level, title, start, end = spans[i]
        if level == 1:
            i += 1
            continue
        if level == 2:
            sec_idx += 1
            sub_idx = 0
            current_h2 = (title, _heading_marker(title))
            # Look ahead to see if any H3 children belong to this H2
            j = i + 1
            children: list[tuple[int, str, int, int]] = []
            while j < len(spans) and spans[j][0] >= 3:
                if spans[j][0] == 3:
                    children.append(spans[j])
                j += 1
            h2_body = _body_between(start, children[0][2] - 1 if children else end)
            if not children:
                # Standalone H2 — emit one chunk for the entire body
                _emit_section_chunks(
                    chunks=chunks,
                    doc_id=doc_id,
                    source=source,
                    sec_idx=sec_idx,
                    sub_idx=None,
                    section_title=current_h2[0],
                    section_marker=current_h2[1],
                    sub_title=None,
                    sub_marker=None,
                    body=h2_body,
                )
                i += 1
                continue
            # H2 has children: emit each child as its own chunk
            for k, (clevel, ctitle, cstart, cend) in enumerate(children, start=1):
                sub_idx += 1
                # The H4-and-below content is part of this child's body
                # naturally because we used the next H3's start as the end
                sub_marker = _heading_marker(ctitle)
                child_body = _body_between(cstart, cend)
                _emit_section_chunks(
                    chunks=chunks,
                    doc_id=doc_id,
                    source=source,
                    sec_idx=sec_idx,
                    sub_idx=sub_idx,
                    section_title=current_h2[0],
                    section_marker=current_h2[1],
                    sub_title=ctitle,
                    sub_marker=sub_marker,
                    body=child_body,
                )
            i = j
            continue
        # Level >= 3 reached without an enclosing H2 — emit as standalone
        sub_idx += 1
        body = _body_between(start, end)
        _emit_section_chunks(
            chunks=chunks,
            doc_id=doc_id,
            source=source,
            sec_idx=sec_idx or 1,
            sub_idx=sub_idx,
            section_title=doc_title,
            section_marker="",
            sub_title=title,
            sub_marker=_heading_marker(title),
            body=body,
        )
        i += 1
    return chunks


# Pull a "1." / "1.2" / "2.4" leading marker out of a heading title.
# Matches both "1. Title" (H2 form, digit-period-space) and
# "1.1 Title" (H3 form, dotted decimal then space).
_NUMERIC_PREFIX_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+")


def _heading_marker(title: str) -> str:
    m = _NUMERIC_PREFIX_RE.match(title)
    return m.group(1) if m else ""


def _strip_marker(title: str) -> str:
    return _NUMERIC_PREFIX_RE.sub("", title).strip()


def _emit_section_chunks(
    *,
    chunks: list[RetrievedChunk],
    doc_id: str,
    source: str,
    sec_idx: int,
    sub_idx: int | None,
    section_title: str,
    section_marker: str,
    sub_title: str | None,
    sub_marker: str | None,
    body: str,
) -> None:
    """Append one or more :class:`RetrievedChunk` objects for a section body.

    Long bodies are soft-split into multiple ``::pN`` chunks. Each chunk
    receives a contextual breadcrumb prefix and full hierarchical metadata.
    """
    if not body or len(body) < 30:
        return

    section_title_clean = _strip_marker(section_title)
    sub_title_clean = _strip_marker(sub_title) if sub_title else None
    section_label = section_marker or str(sec_idx)
    pieces = _soft_split(body)

    for piece_idx, piece in enumerate(pieces, start=1):
        if len(piece) < 30:
            continue
        if sub_title_clean is not None and sub_marker is not None:
            breadcrumb = (
                f"[{section_label}. {section_title_clean} / "
                f"{sub_marker} {sub_title_clean}]"
            )
            chunk_id = (
                f"{doc_id}::sec{sec_idx}::sub{sub_idx}::p{piece_idx}"
            )
            metadata = {
                "doc_id": doc_id,
                "section": section_title_clean,
                "section_marker": section_marker,
                "subsection": sub_title_clean,
                "subsection_marker": sub_marker,
                "level": 2,
            }
        else:
            breadcrumb = f"[{section_label}. {section_title_clean}]"
            chunk_id = f"{doc_id}::sec{sec_idx}::p{piece_idx}"
            metadata = {
                "doc_id": doc_id,
                "section": section_title_clean,
                "section_marker": section_marker,
                "level": 1,
            }

        text = f"{breadcrumb}\n{piece}"
        chunks.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                text=text,
                source=source,
                entities=extract_entities(piece),
                metadata=metadata,
            )
        )


def preprocess_text(
    raw: str,
    source: str = "",
    doc_id: str = "doc",
) -> list[RetrievedChunk]:
    """Run the full pipeline on a single document.

    Parameters
    ----------
    raw     : entire raw text of one document
    source  : human-readable source string copied to every chunk
    doc_id  : short identifier used in chunk_id construction
    """
    cleaned = normalize_latex(raw)

    # Route based on the input shape: ATX-headed markdown gets a dedicated
    # hierarchical splitter; everything else falls back to the CJK ordinal
    # pipeline.
    if _looks_like_markdown(cleaned):
        return _preprocess_markdown(cleaned, source=source, doc_id=doc_id)

    chunks: list[RetrievedChunk] = []

    sections = _split_by_pattern(cleaned, _SECTION_RE)

    # Preamble (text before the first 一、) — keep ONLY if it carries content
    # beyond the bare document title. The Shenzhen corpus starts with the
    # title "肺部CT影像学良恶性鉴别核心解析报告" which is ~18 chars and provides
    # no retrieval value, so we drop it.
    if sections and sections[0][0] == "":
        preamble = sections[0][1].strip()
        if len(preamble) >= 80:
            chunks.append(
                RetrievedChunk(
                    chunk_id=f"{doc_id}::preamble",
                    text=preamble,
                    source=source,
                    entities=extract_entities(preamble),
                    metadata={"doc_id": doc_id, "section": "preamble", "level": 0},
                )
            )
        sections = sections[1:]

    for sec_idx, (sec_marker, sec_body) in enumerate(sections, start=1):
        section_title = _first_title(sec_body, max_len=18)
        sub_parts = _split_by_pattern(sec_body, _SUBSECTION_RE)

        # No numbered subsections — emit the whole section, possibly soft-split
        if all(marker == "" for marker, _ in sub_parts):
            for piece_idx, piece in enumerate(_soft_split(sec_body), start=1):
                if len(piece) < 60:
                    continue
                chunks.append(
                    RetrievedChunk(
                        chunk_id=f"{doc_id}::sec{sec_idx}::p{piece_idx}",
                        text=piece,
                        source=source,
                        entities=extract_entities(piece),
                        metadata={
                            "doc_id": doc_id,
                            "section": section_title,
                            "section_marker": sec_marker,
                            "level": 1,
                        },
                    )
                )
            continue

        for sub_marker, sub_body in sub_parts:
            if not sub_body:
                continue
            # Drop the section's "introductory blurb" before "1." — it usually
            # restates the section title plus one filler sentence and adds no
            # retrieval value beyond what the numbered subsections cover.
            if sub_marker == "":
                continue
            sub_title = _first_title(sub_body, max_len=14)
            for piece_idx, piece in enumerate(_soft_split(sub_body), start=1):
                if len(piece) < 30:
                    continue
                contextualized = (
                    f"【{section_title} / {sub_marker} {sub_title}】\n{piece}"
                )
                chunks.append(
                    RetrievedChunk(
                        chunk_id=(
                            f"{doc_id}::sec{sec_idx}::"
                            f"sub{sub_marker.rstrip('.')}::p{piece_idx}"
                        ),
                        text=contextualized,
                        source=source,
                        entities=extract_entities(piece),
                        metadata={
                            "doc_id": doc_id,
                            "section": section_title,
                            "section_marker": sec_marker,
                            "subsection": sub_title,
                            "subsection_marker": sub_marker,
                            "level": 2,
                        },
                    )
                )
    return chunks


def preprocess_file(
    path: str | Path,
    source: str | None = None,
    doc_id: str | None = None,
) -> list[RetrievedChunk]:
    p = Path(path)
    raw = p.read_text(encoding="utf-8")
    return preprocess_text(
        raw,
        source=source or p.name,
        doc_id=doc_id or p.stem,
    )
