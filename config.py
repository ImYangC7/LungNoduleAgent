"""Pipeline configuration — loaded from a YAML file."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class SpotterConfig:
    enabled: bool = True
    # Each entry: {"type": "classical"|"yolo"|"mmdet"|"custom", ...kwargs}
    detectors: list = field(default_factory=lambda: [{"type": "classical"}])
    max_concurrency: Optional[int] = None
    fail_fast: bool = True
    cluster_eps: float = 0.5
    cluster_min_samples: int = 2
    cluster_min_unique_experts: int = 2
    iou_threshold: float = 0.3
    max_masks: Optional[int] = 1
    # {"model": "...", "api_base": "...", "api_key": "..."} or null to disable VLM filtering
    panel: Optional[dict] = None


@dataclass
class SizerConfig:
    enabled: bool = True
    pixel_spacing_cm: float = 0.02806


@dataclass
class RadiologistConfig:
    enabled: bool = True
    mode: str = "server"
    server_url: str = "http://localhost:8000"
    model_path: Optional[str] = None
    max_new_tokens: int = 256


@dataclass
class DoctorConfig:
    enabled: bool = True
    mode: str = "mas"
    debate_style: str = "cross"
    max_rounds: int = 3
    early_stop: bool = True
    # Each entry: {"role": "radiologist"|"pathologist"|"oncologist", "model": "...", "api_base": "...", "api_key": "..."}
    judges: list = field(default_factory=lambda: [
        {"role": "radiologist", "model": "gpt-4o",
         "api_base": "", "api_key": ""},
        {"role": "pathologist", "model": "claude-sonnet-4-5",
         "api_base": "", "api_key": ""},
        {"role": "oncologist", "model": "qwen3-vl-235b-a22b-instruct",
         "api_base": "", "api_key": ""},
    ])
    # Summary/single-mode model: {"model": "...", "api_base": "...", "api_key": "..."}
    summary: Optional[dict] = None


@dataclass
class PipelineConfig:
    spotter:     SpotterConfig     = field(default_factory=SpotterConfig)
    sizer:       SizerConfig       = field(default_factory=SizerConfig)
    radiologist: RadiologistConfig = field(default_factory=RadiologistConfig)
    doctor:      DoctorConfig      = field(default_factory=DoctorConfig)
    output_dir:  str = "./lungnoduleagent_runs"
    concurrency: int = 4
    verbose:     bool = False

    @classmethod
    def load(cls, path: str | Path) -> "PipelineConfig":
        try:
            import yaml
        except ImportError:
            raise ImportError("pip install pyyaml") from None

        with open(path) as f:
            raw = yaml.safe_load(f) or {}

        def _build(klass, data):
            if not isinstance(data, dict):
                return klass()
            valid = set(klass.__dataclass_fields__)
            return klass(**{k: v for k, v in data.items() if k in valid})

        stages = raw.get("stages", {})
        return cls(
            spotter     = _build_spotter(stages.get("spotter", {})),
            sizer       = _build(SizerConfig,       stages.get("sizer", {})),
            radiologist = _build(RadiologistConfig, stages.get("radiologist", {})),
            doctor      = _build_doctor(stages.get("doctor", {})),
            output_dir  = raw.get("output_dir", cls.output_dir),
            concurrency = raw.get("concurrency", cls.concurrency),
            verbose     = bool(raw.get("verbose", False)),
        )


def _build_spotter(data: dict) -> SpotterConfig:
    if not isinstance(data, dict):
        return SpotterConfig()
    d = dict(data)
    # Backward compat: detector: str → detectors: list[dict]
    if "detector" in d and "detectors" not in d:
        dtype = d.pop("detector", "classical")
        yolo_weights = d.pop("yolo_weights", None)
        if dtype == "yolo+classical":
            specs = []
            if yolo_weights:
                specs.append({"type": "yolo", "weights_path": yolo_weights})
            specs.append({"type": "classical"})
            d["detectors"] = specs
        else:
            spec: dict = {"type": dtype.split("+")[0]}
            if dtype == "yolo" and yolo_weights:
                spec["weights_path"] = yolo_weights
            d["detectors"] = [spec]
    else:
        d.pop("detector", None)
        d.pop("yolo_weights", None)
    # Backward compat: panel: str → panel: dict
    if isinstance(d.get("panel"), str) and d["panel"]:
        d["panel"] = {
            "model": d["panel"],
            "api_base": d.pop("panel_api_base", None),
            "api_key": d.pop("panel_api_key", "dummy"),
        }
    else:
        d.pop("panel_api_base", None)
        d.pop("panel_api_key", None)
    valid = set(SpotterConfig.__dataclass_fields__)
    return SpotterConfig(**{k: v for k, v in d.items() if k in valid})


def _build_doctor(data: dict) -> DoctorConfig:
    if not isinstance(data, dict):
        return DoctorConfig()
    d = dict(data)
    # Backward compat: judge_models + api_base + api_key → judges list
    if "judge_models" in d and "judges" not in d:
        models = d.pop("judge_models", [])
        api_base = d.pop("api_base", "")
        api_key = d.pop("api_key", "")
        roles = ["radiologist", "pathologist", "oncologist", "pulmonologist"]
        d["judges"] = [
            {"role": roles[i], "model": m, "api_base": api_base, "api_key": api_key}
            for i, m in enumerate(models[:4])
        ]
        if "model" in d and "summary" not in d:
            d["summary"] = {"model": d.pop("model"), "api_base": api_base, "api_key": api_key}
    else:
        d.pop("judge_models", None)
        d.pop("api_base", None)
        d.pop("api_key", None)
        d.pop("model", None)
    valid = set(DoctorConfig.__dataclass_fields__)
    return DoctorConfig(**{k: v for k, v in d.items() if k in valid})
