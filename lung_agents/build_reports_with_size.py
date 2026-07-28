#!/usr/bin/env python3
"""Back-compat wrapper → ``process/build_reports_with_size.py``.

Writes the ``*_with_size.jsonl`` series under ``shenzhen_processed/``.
"""
from __future__ import annotations

import runpy
from pathlib import Path

if __name__ == "__main__":
    target = Path(__file__).resolve().parents[1] / "process" / "build_reports_with_size.py"
    runpy.run_path(str(target), run_name="__main__")
