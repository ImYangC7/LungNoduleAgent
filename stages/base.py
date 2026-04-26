"""BaseStage — common run-and-catch template for all pipeline stages."""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from ..case import PipelineCase


class BaseStage(ABC):
    """Template: check enabled → guard → execute → catch errors."""

    def __init__(self, cfg, verbose: bool = False):
        self._cfg = cfg
        self._log = logging.getLogger(type(self).__name__)
        self._verbose = verbose

    async def run(self, case: PipelineCase) -> None:
        if not self._cfg.enabled:
            return
        if not self._guard(case):
            return
        try:
            await self._execute(case)
        except Exception as exc:
            key = type(self).__name__.lower().replace("stage", "")
            self._log.warning("%s failed for %s: %s", type(self).__name__, case.case_id, exc)
            case.errors[key] = str(exc)

    def _guard(self, case: PipelineCase) -> bool:
        """Return False to skip execution (override in subclasses as needed)."""
        return True

    @abstractmethod
    async def _execute(self, case: PipelineCase) -> None: ...
