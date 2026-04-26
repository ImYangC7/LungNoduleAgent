"""Stage 3 — Radiology report generation via NVIDIA DAM.

mode=server  Call a running OpenAI-compatible DAM HTTP server.
             Start it with: simulated_radiologist/dam_server.py --port 8000
mode=direct  Load the DAM model in-process (requires the checkpoint path).

Set enabled=False to supply reports externally (--report / JSONL caption).
"""
from __future__ import annotations

import base64
import io

from ..case import PipelineCase
from ..config import RadiologistConfig
from .base import BaseStage

_PROMPT = (
    "Describe this lung nodule in formal radiological style. "
    "Cover: lobar location, density (solid/part-solid/ground-glass), "
    "morphology, margin, air bronchogram, cavity, nodule-lung interface, "
    "adjacent changes. Be concise (3–6 sentences). "
    "Do not include a diagnosis or malignancy assessment."
)


class RadiologistStage(BaseStage):
    def __init__(self, cfg: RadiologistConfig, verbose: bool = False):
        super().__init__(cfg, verbose=verbose)

    def _guard(self, case: PipelineCase) -> bool:
        return case.mask_path is not None and case.mask_path.exists()

    async def _execute(self, case: PipelineCase) -> None:
        report = (self._call_server(case) if self._cfg.mode == "server"
                  else self._call_direct(case))
        case.raw_report = report
        # Append the size suffix measured by SizerStage (if any), replacing
        # whatever was in case.report — no fragile string-matching needed.
        case.report = (report.rstrip() + "  " + case.size_suffix) if case.size_suffix else report
        self._log.info("%s → %d chars", case.case_id, len(report))
        if self._verbose:
            print(f"\n── CT Report [{case.case_id}] ──────────────────────────")
            print(case.report)
            print("─" * 54)

    def _call_server(self, case: PipelineCase) -> str:
        import httpx
        from PIL import Image

        ct, mask = Image.open(case.image_path).convert("RGB"), Image.open(case.mask_path).convert("L")
        rgba = ct.copy()
        rgba.putalpha(mask)
        buf = io.BytesIO()
        rgba.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()

        payload = {
            "model": "describe_anything_model",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": _PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ]}],
            "max_tokens": self._cfg.max_new_tokens,
            "temperature": 0.2,
        }
        resp = httpx.post(
            f"{self._cfg.server_url.rstrip('/')}/chat/completions",
            json=payload, timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    def _call_direct(self, case: PipelineCase) -> str:
        if not self._cfg.model_path:
            raise RuntimeError(
                "RadiologistConfig.model_path must be set for direct mode.")
        from simulated_radiologist.training.production_infer import infer_single
        return infer_single(
            model_path=self._cfg.model_path,
            image_path=str(case.image_path),
            mask_path=str(case.mask_path),
            prompt=_PROMPT,
            max_new_tokens=self._cfg.max_new_tokens,
        )
