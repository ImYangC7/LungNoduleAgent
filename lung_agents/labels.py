"""Lung adenocarcinoma malignancy taxonomy.

Three classes ordered from least to most malignant:

    AIS  (浸润前腺癌, Adenocarcinoma In Situ)        — severity 1
    MIA  (微浸润腺癌, Minimally Invasive Adeno.)     — severity 2
    IAC  (浸润性腺癌, Invasive Adenocarcinoma)       — severity 3
"""
from __future__ import annotations

import re

# Canonical English short codes (used internally and as the label that judge
# agents must emit). Order matters: from least to most malignant.
ALL_LABELS: tuple[str, ...] = ("AIS", "MIA", "IAC")

LABEL_TO_SEVERITY: dict[str, int] = {label: i + 1 for i, label in enumerate(ALL_LABELS)}

LABEL_TO_CN: dict[str, str] = {
    "AIS": "浸润前腺癌",
    "MIA": "微浸润腺癌",
    "IAC": "浸润性腺癌",
}

CN_TO_LABEL: dict[str, str] = {v: k for k, v in LABEL_TO_CN.items()}

LABEL_TO_LONG_EN: dict[str, str] = {
    "AIS": "Adenocarcinoma In Situ (pre-invasive, lowest malignancy)",
    "MIA": "Minimally Invasive Adenocarcinoma (intermediate malignancy)",
    "IAC": "Invasive Adenocarcinoma (highest malignancy)",
}

# Regex matches:
#   "JUDGEMENT: AIS"      / "判决：MIA"
#   case-insensitive, allows surrounding whitespace
_JUDGEMENT_RE = re.compile(
    r"(?:JUDGEMENT|JUDGMENT|VERDICT|判决|判断|分类)\s*[:：]\s*([A-Za-z\u4e00-\u9fff]+)",
    re.IGNORECASE,
)


def normalize_label(raw: str | None) -> str | None:
    """Map any spelling (English code, Chinese, full form) to a canonical label.

    Returns ``None`` if it cannot be mapped — caller decides how to handle the
    abstention.
    """
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None

    upper = text.upper()
    if upper in ALL_LABELS:
        return upper

    # Chinese full term
    if text in CN_TO_LABEL:
        return CN_TO_LABEL[text]

    # Allow some long-form aliases
    aliases = {
        "ADENOCARCINOMAINSITU": "AIS",
        "PREINVASIVE": "AIS",
        "MINIMALLYINVASIVE": "MIA",
        "MINIMALLYINVASIVEADENOCARCINOMA": "MIA",
        "INVASIVE": "IAC",
        "INVASIVEADENOCARCINOMA": "IAC",
    }
    flat = re.sub(r"[\s\-_]", "", upper)
    return aliases.get(flat)


def extract_label_from_response(content: str) -> str | None:
    """Pull the JUDGEMENT line out of an agent's response and normalize it."""
    if not content:
        return None
    match = _JUDGEMENT_RE.search(content)
    if not match:
        # Fallback: try to find the canonical label in the last 80 chars.
        tail = content.strip()[-120:]
        for label in ALL_LABELS:
            if re.search(rf"\b{label}\b", tail):
                return label
        return None
    return normalize_label(match.group(1))
