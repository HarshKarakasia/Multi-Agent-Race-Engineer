import json
from typing import Optional
from openai import OpenAI
from src.agents.base_agent import BaseAgent
from src.core.config import settings, OPENROUTER_BASE_URL
from src.core.prompts import SYNTHESIZER_SYSTEM_PROMPT


class SynthesizerAgent(BaseAgent):
    def __init__(self):
        super().__init__(name="Response Synthesizer", description="Converts structured agent outputs into final response.")
        self.client = OpenAI(api_key=settings.openrouter_api_key, base_url=OPENROUTER_BASE_URL)

    def _build_prompt(
        self,
        user_query: str,
        tire_data: Optional[dict],
        context_data: Optional[dict],
        strategy_data: Optional[dict],
        circuit_metadata: Optional[dict] = None,
    ) -> str:
        return (
            f'User Query: "{user_query}"\n\n'
            f"--- Tyre Agent Output ---\n{json.dumps(tire_data, indent=2) if tire_data else 'Not available'}\n\n"
            f"--- Race Context Output ---\n{json.dumps(context_data, indent=2) if context_data else 'Not available'}\n\n"
            f"--- Circuit Metadata ---\n{json.dumps(circuit_metadata, indent=2) if circuit_metadata else 'Not specified'}\n\n"
            f"--- Strategy Agent Output ---\n{json.dumps(strategy_data, indent=2) if strategy_data else 'Not available'}\n\n"
            f"Produce the final race engineer response strictly grounded in the above outputs."
        )

    def run(
        self,
        user_query: str,
        tire_data: Optional[dict] = None,
        context_data: Optional[dict] = None,
        strategy_data: Optional[dict] = None,
        circuit_metadata: Optional[dict] = None,
    ) -> str:
        prompt = self._build_prompt(user_query, tire_data, context_data, strategy_data, circuit_metadata)
        try:
            response = self.client.chat.completions.create(
                model=settings.openrouter_model,
                messages=[
                    {"role": "system", "content": SYNTHESIZER_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                seed=42,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"[Synthesizer] LLM call failed: {e}. Falling back to template response.")
            action = (strategy_data or {}).get("primary_action", "Unable to determine action — missing strategy analysis")
            resp = f"**{action}**\n\n**Reasoning:**\n"
            if context_data:
                if context_data.get("track_status") and context_data.get("track_status") != "unknown":
                    resp += f"- Track status: {context_data.get('track_status')}\n"
                if context_data.get("lap_number") is not None:
                    resp += f"- Lap: {context_data.get('lap_number')} / {context_data.get('total_laps') or '?'}\n"
                if context_data.get("gap_to_target") is not None:
                    resp += f"- Gap to competitor: {context_data.get('gap_to_target')}s\n"
                if context_data.get("missing_context"):
                    resp += f"- Missing race context: {', '.join(context_data['missing_context'])}\n"
            if tire_data:
                if tire_data.get("current_life") is not None:
                    resp += (
                        f"- Tyres: {tire_data.get('current_compound')} ({tire_data.get('current_life')} laps), "
                        f"status: {tire_data.get('pace_status')}, estimated cliff: lap {tire_data.get('estimated_dropoff_lap')}\n"
                    )
                if tire_data.get("missing_telemetry"):
                    resp += f"- Missing telemetry: {', '.join(tire_data['missing_telemetry'])}\n"
            if circuit_metadata:
                resp += (
                    f"- Circuit traits: overtaking difficulty {circuit_metadata.get('overtaking_difficulty')}, "
                    f"pit loss {circuit_metadata.get('pit_lane_time_loss')}s — {circuit_metadata.get('tactical_bias')}\n"
                )
            return resp


if __name__ == "__main__":
    agent = SynthesizerAgent()
    result = agent.run(
        user_query="Should we pit?",
        strategy_data={"primary_action": "Pit next lap to prevent undercut"},
        context_data={"gap_to_target": 1.2},
        tire_data={"current_compound": "Hard", "current_life": 28, "pace_status": "cliff_approaching"},
    )
    print(result)
