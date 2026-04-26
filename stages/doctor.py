"""Stage 4 — Multi-agent clinical diagnosis (lung_agents).

mode=mas    Three heterogeneous specialty judges debate until half-majority
            consensus (Radiologist / Pathologist / Oncologist).
mode=single One direct LLM call — cheaper baseline.
"""
from __future__ import annotations

from ..case import PipelineCase
from ..config import DoctorConfig
from .base import BaseStage

_SINGLE_SYSTEM = """\
You are a senior thoracic radiologist. Classify the lung nodule shown in
the attached chest CT crop into exactly one of three malignancy classes:

  * AIS — adenocarcinoma in situ (pure ground-glass, lepidic, non-invasive)
  * MIA — minimally invasive adenocarcinoma (≤30mm, solid component ≤5mm)
  * IAC — invasive adenocarcinoma (predominantly solid, or part-solid with
          solid component >5mm, or frank invasive features)

Respond with a brief 2–4 sentence reasoning, then end with EXACTLY:
JUDGEMENT: <AIS|MIA|IAC>
"""


class DoctorStage(BaseStage):
    def __init__(self, cfg: DoctorConfig, verbose: bool = False):
        super().__init__(cfg, verbose=verbose)

    def _guard(self, case: PipelineCase) -> bool:
        return bool(case.report)

    async def _execute(self, case: PipelineCase) -> None:
        result = await (
            self._single(case) if self._cfg.mode == "single"
            else self._mas(case)
        )
        case.diagnosis       = result["label"]
        case.rationale       = result["rationale"]
        case.consensus_round = result.get("consensus_round")
        case.meta["doctor_rounds"] = result.get("rounds_taken", 1)
        if result.get("conversation"):
            case.meta["conversation"] = result["conversation"]
        self._log.info("%s → %s (round %s)",
                       case.case_id, case.diagnosis, case.consensus_round)

    async def _single(self, case: PipelineCase) -> dict:
        from agentbase.model.litellm_model import LiteLLMModel
        from agentbase.model.schema import Message
        from lung_agents.judge_agent import JudgeAgent
        from lung_agents.labels import extract_label_from_response

        spec = self._cfg.summary or (self._cfg.judges[0] if self._cfg.judges else {})
        model_id = spec.get("model", "gpt-4o")
        if "/" not in model_id:
            model_id = f"openai/{model_id}"
        model = LiteLLMModel(
            model_id,
            api_base=spec.get("api_base", ""),
            api_key=spec.get("api_key", "dummy"),
        )
        content = JudgeAgent._build_multimodal_content(case.report, case.image_path)
        response = await model.call_with_history(
            [Message.system(_SINGLE_SYSTEM), Message.user(content)])
        text = response.content or ""
        return {"label": extract_label_from_response(text),
                "rationale": text, "rounds_taken": 1}

    async def _mas(self, case: PipelineCase) -> dict:
        from agentbase.model.litellm_model import LiteLLMModel
        from lung_agents.judges import build_judges
        from lung_agents.summary_agent import SummaryAgent
        from lung_agents.orchestrator import DebateOrchestrator
        from lung_agents.dataset import LungCase

        judges = build_judges(self._cfg.judges, with_graphrag_tool=False)

        summary_agent = None
        if self._cfg.debate_style == "summary" and self._cfg.summary:
            s = self._cfg.summary
            model_id = s["model"]
            if "/" not in model_id:
                model_id = f"openai/{model_id}"
            model = LiteLLMModel(
                model_id,
                api_base=s.get("api_base", ""),
                api_key=s.get("api_key", "dummy"),
            )
            summary_agent = SummaryAgent(model)

        orchestrator = DebateOrchestrator(
            judges=judges,
            summary_agent=summary_agent,
            max_rounds=self._cfg.max_rounds,
            debate_style=self._cfg.debate_style,
            early_stop=self._cfg.early_stop,
            verbose=self._verbose,
        )

        result = await orchestrator.run(LungCase(
            case_id=case.case_id, report=case.report,
            image_path=case.image_path, mask_path=case.mask_path,
            gt_label=case.gt_label))

        conversation = _serialize_conversation(result.conversation.rounds)

        rationale = ""
        if result.conversation.rounds:
            last = result.conversation.rounds[-1]
            rationale = "\n\n".join(
                f"[{r.agent_name}]\n{r.content}" for r in last.responses)
        return {
            "label": result.predicted_label,
            "rationale": rationale,
            "consensus_round": result.consensus_round,
            "rounds_taken": result.rounds_taken,
            "conversation": conversation,
        }


def _serialize_conversation(rounds) -> list:
    return [
        {
            "round_num": r.round_num,
            "responses": [
                {
                    "agent": resp.agent_name,
                    "role": resp.role,
                    "judgement": resp.judgement,
                    "content": resp.content,
                }
                for resp in r.responses
            ],
            "summary": r.summary,
        }
        for r in rounds
    ]
