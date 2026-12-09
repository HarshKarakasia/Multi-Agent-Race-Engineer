import json
from typing import Optional
from openai import OpenAI

from src.agents.base_agent import BaseAgent
from src.core.schemas import StrategyRecommendationOutput, TireAnalysisOutput
from src.core.config import settings, OPENROUTER_BASE_URL
from src.core.prompts import STRATEGY_AGENT_SYSTEM_PROMPT
from src.rag.strategy_retriever import StrategyRetriever


class StrategyAgent(BaseAgent):
    def __init__(self):
        super().__init__(name="Strategy Agent", description="Formulates pit strategy using RAG and LLM reasoning.")
        self.client = OpenAI(api_key=settings.openrouter_api_key, base_url=OPENROUTER_BASE_URL)
        self.retriever = StrategyRetriever()

    def _build_prompt(
        self,
        gap: Optional[float],
        pit_loss: Optional[float],
        tire: Optional[TireAnalysisOutput],
        rag_context: str,
        circuit_metadata: Optional[dict] = None,
        context_data: Optional[dict] = None,
        user_query: Optional[str] = None,
    ) -> str:
        prompt = ""
        if user_query:
            prompt += f'User Query: "{user_query}"\n\n'

        if tire:
            prompt += (
                f"Tyre State:\n"
                f"- Compound: {tire.current_compound or 'Unknown'}, Age: {tire.current_life if tire.current_life is not None else 'Unknown'} laps\n"
                f"- Status: {tire.pace_status}, Estimated cliff: {f'lap {tire.estimated_dropoff_lap}' if tire.estimated_dropoff_lap is not None else 'Unknown'}\n"
                f"- Pace delta to fresh tyres: {f'{tire.pace_delta_to_next_compound}s (estimated={tire.pace_delta_is_estimated})' if tire.pace_delta_to_next_compound is not None else 'Unknown'}\n"
                f"- Data Basis: {tire.data_basis or 'N/A'}\n"
                f"- Missing Tyre Telemetry: {json.dumps(tire.missing_telemetry)}\n\n"
            )
        else:
            prompt += "Tyre State: Not provided in query/telemetry.\n\n"

        ctx = context_data or {}
        prompt += (
            f"Race & Track State:\n"
            f"- Track Status: {ctx.get('track_status', 'unknown')}\n"
            f"- Current Lap: {ctx.get('lap_number', 'Unknown')} / Total Laps: {ctx.get('total_laps', 'Unknown')} (Remaining: {ctx.get('laps_remaining', 'Unknown')})\n"
            f"- Gap to competitor: {f'{gap}s' if gap is not None else 'Unknown'}\n"
            f"- Pit lane time loss (green flag): {f'{pit_loss}s' if pit_loss is not None else 'Unknown (~18-25s typical)'}\n"
            f"- Anomalies: {json.dumps(ctx.get('anomalies', []))}\n"
            f"- Missing Context: {json.dumps(ctx.get('missing_context', []))}\n\n"
        )

        if circuit_metadata:
            prompt += (
                f"Circuit Characteristics:\n"
                f"- Track Type: {circuit_metadata.get('track_type', 'Unknown')}\n"
                f"- Overtaking Difficulty: {circuit_metadata.get('overtaking_difficulty', 'Unknown')}\n"
                f"- Degradation Level: {circuit_metadata.get('degradation_level', 'Unknown')}\n"
                f"- Tactical Bias: {circuit_metadata.get('tactical_bias', 'Unknown')}\n"
                f"- Typical Strategy: {circuit_metadata.get('typical_strategy', 'Unknown')}\n\n"
            )
        else:
            prompt += "Circuit Characteristics: Not specified.\n\n"

        prompt += (
            f"{rag_context}\n\n"
            f"Based strictly on these inputs and RAG guidelines, output your StrategyRecommendationOutput as JSON."
        )
        return prompt

    def run(
        self,
        gap_to_competitor: Optional[float] = None,
        pit_loss_time: Optional[float] = None,
        tire_analysis: Optional[dict] = None,
        circuit_metadata: Optional[dict] = None,
        context_data: Optional[dict] = None,
        circuit_name: Optional[str] = None,
        user_query: Optional[str] = None,
    ) -> StrategyRecommendationOutput:
        tire = TireAnalysisOutput(**tire_analysis) if tire_analysis else None
        track_status = (context_data or {}).get("track_status")

        rag_context = self.retriever.get_stint_patterns(
            compound=tire.current_compound if tire else None,
            stint_length=tire.current_life if tire else None,
            circuit_name=circuit_name,
            track_status=track_status,
            query_text=user_query,
        )
        prompt = self._build_prompt(
            gap=gap_to_competitor,
            pit_loss=pit_loss_time,
            tire=tire,
            rag_context=rag_context,
            circuit_metadata=circuit_metadata,
            context_data=context_data,
            user_query=user_query,
        )
        try:
            response = self.client.chat.completions.create(
                model=settings.openrouter_model,
                messages=[
                    {"role": "system", "content": STRATEGY_AGENT_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.0,
                seed=42,
            )
            raw = response.choices[0].message.content
            return StrategyRecommendationOutput(**json.loads(raw))
        except Exception as e:
            print(f"[StrategyAgent] LLM call failed: {e}. Falling back to heuristics.")
            reasons = []
            missing = list((context_data or {}).get("missing_context", []))
            if track_status in ("safety_car", "vsc"):
                reasons.append("safety_car_window")
                action = f"Consider boxing under {track_status.upper()} (confirm tire age and gap behind)"
                return StrategyRecommendationOutput(
                    primary_action=action,
                    risk_level="Low",
                    reasoning_tags=reasons,
                    missing_inputs=missing,
                    confidence="Medium",
                )
            if tire and tire.pace_status in ["cliff_reached", "cliff_approaching"]:
                reasons.append("tire_cliff_imminent")
                if gap_to_competitor is not None and gap_to_competitor < 2.0:
                    action = "Pit next lap to prevent undercut"
                    reasons.append("undercut_defense")
                else:
                    action = "Pit within 3 laps"
                return StrategyRecommendationOutput(
                    primary_action=action,
                    risk_level="Medium",
                    reasoning_tags=reasons,
                    missing_inputs=missing,
                    confidence="Medium",
                )
            return StrategyRecommendationOutput(
                primary_action="Hold position / gather missing telemetry before pitting",
                risk_level="Low",
                reasoning_tags=["insufficient_telemetry"] if missing else ["pace_optimal"],
                missing_inputs=missing,
                confidence="Low" if missing else "Medium",
            )


if __name__ == "__main__":
    agent = StrategyAgent()
    mock_tire = {
        "current_compound": "Hard",
        "current_life": 28,
        "estimated_dropoff_lap": 29,
        "pace_status": "cliff_approaching",
        "pace_delta_to_next_compound": -2.5,
    }
    result = agent.run(gap_to_competitor=1.2, pit_loss_time=22.0, tire_analysis=mock_tire)
    print(result.model_dump_json(indent=2))
