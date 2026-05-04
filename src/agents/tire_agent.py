import json
from openai import OpenAI
from src.agents.base_agent import BaseAgent
from src.core.schemas import TireAnalysisOutput
from src.core.config import settings, OPENROUTER_BASE_URL
from src.core.prompts import TIRE_AGENT_SYSTEM_PROMPT
from src.rag.tire_retriever import TireRetriever

class TireAgent(BaseAgent):
    def __init__(self):
        super().__init__(name="Tire Agent", description="Analyzes tire degradation and pace deltas using RAG.")
        self.client = OpenAI(api_key=settings.openrouter_api_key, base_url=OPENROUTER_BASE_URL)
        self.retriever = TireRetriever()

    def _build_prompt(self, current_compound: str, current_life: int, rag_context: str, circuit_metadata: dict = None) -> str:
        prompt = (
            f"Current Situation:\n"
            f"- Compound: {current_compound}\n"
            f"- Laps on tyre: {current_life}\n\n"
        )
        if circuit_metadata:
            prompt += (
                f"Track Context:\n"
                f"- Degradation Level: {circuit_metadata.get('degradation_level', 'Unknown')}\n"
                f"- Track Type: {circuit_metadata.get('track_type', 'Unknown')}\n\n"
            )
        prompt += (
            f"{rag_context}\n\n"
            f"Based on this historical data and track context, provide your structured analysis as JSON."
        )
        return prompt

    def run(self, current_compound: str, current_life: int, circuit_metadata: dict = None) -> TireAnalysisOutput:
        rag_context = self.retriever.get_compound_data(compound=current_compound)
        prompt = self._build_prompt(current_compound, current_life, rag_context, circuit_metadata)
        try:
            response = self.client.chat.completions.create(
                model=settings.openrouter_model,
                messages=[
                    {"role": "system", "content": TIRE_AGENT_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
            )
            raw = response.choices[0].message.content
            return TireAnalysisOutput(**json.loads(raw))
        except Exception as e:
            print(f"[TireAgent] LLM call failed: {e}. Falling back to heuristics.")
            cliff_thresholds = {"soft": 12, "medium": 20, "hard": 30}
            cliff_lap = cliff_thresholds.get(current_compound.lower(), 20)
            if current_life >= cliff_lap:         status = "cliff_reached"
            elif current_life >= cliff_lap - 3:   status = "cliff_approaching"
            elif current_life >= cliff_lap // 2:  status = "degrading"
            else:                                  status = "optimal"
            return TireAnalysisOutput(
                current_compound=current_compound,
                current_life=current_life,
                estimated_dropoff_lap=cliff_lap,
                pace_status=status,
                pace_delta_to_next_compound=round(-1.5 - current_life * 0.1, 2),
            )


if __name__ == "__main__":
    agent = TireAgent()
    result = agent.run(current_compound="Hard", current_life=28)
    print(result.model_dump_json(indent=2))
