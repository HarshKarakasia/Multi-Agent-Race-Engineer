import json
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

    def _build_prompt(self, gap: float, pit_loss: float, tire: TireAnalysisOutput, rag_context: str, circuit_metadata: dict = None) -> str:
        prompt = (
            f"Tyre State:\n"
            f"- Compound: {tire.current_compound}, Age: {tire.current_life} laps\n"
            f"- Status: {tire.pace_status}, Estimated cliff: lap {tire.estimated_dropoff_lap}\n"
            f"- Pace delta to fresh tyres: {tire.pace_delta_to_next_compound}s\n\n"
            f"Track State:\n"
            f"- Gap to competitor: {gap}s\n"
            f"- Pit lane time loss: {pit_loss}s\n\n"
        )
        if circuit_metadata:
            prompt += (
                f"Track Context:\n"
                f"- Overtaking Difficulty: {circuit_metadata.get('overtaking_difficulty', 'Unknown')}\n"
                f"- Tactical Bias: {circuit_metadata.get('tactical_bias', 'Unknown')}\n"
                f"- Typical Strategy: {circuit_metadata.get('typical_strategy', 'Unknown')}\n\n"
            )
        prompt += (
            f"{rag_context}\n\n"
            f"Based on this, output your strategy recommendation as JSON."
        )
        return prompt

    def run(self, gap_to_competitor: float, pit_loss_time: float, tire_analysis: dict, circuit_metadata: dict = None) -> StrategyRecommendationOutput:
        tire = TireAnalysisOutput(**tire_analysis)
        rag_context = self.retriever.get_stint_patterns(
            compound=tire.current_compound,
            stint_length=tire.current_life
        )
        prompt = self._build_prompt(gap_to_competitor, pit_loss_time, tire, rag_context, circuit_metadata)
        try:
            response = self.client.chat.completions.create(
                model=settings.openrouter_model,
                messages=[
                    {"role": "system", "content": STRATEGY_AGENT_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.2,
            )
            raw = response.choices[0].message.content
            return StrategyRecommendationOutput(**json.loads(raw))
        except Exception as e:
            print(f"[StrategyAgent] LLM call failed: {e}. Falling back to heuristics.")
            reasons = []
            if tire.pace_status in ["cliff_reached", "cliff_approaching"]:
                reasons.append("tire_cliff_imminent")
                action = "Pit next lap to prevent undercut" if gap_to_competitor < 2.0 else "Pit within 3 laps"
                risk = "Medium"
                if gap_to_competitor < 2.0: reasons.append("undercut_defense")
            else:
                action, risk = "Extend stint", "Low"
                reasons.append("pace_optimal")
            return StrategyRecommendationOutput(primary_action=action, risk_level=risk, reasoning_tags=reasons)


if __name__ == "__main__":
    agent = StrategyAgent()
    mock_tire = {"current_compound": "Hard", "current_life": 28, "estimated_dropoff_lap": 30,
                 "pace_status": "cliff_approaching", "pace_delta_to_next_compound": -2.5}
    result = agent.run(gap_to_competitor=1.2, pit_loss_time=22.0, tire_analysis=mock_tire)
    print(result.model_dump_json(indent=2))
