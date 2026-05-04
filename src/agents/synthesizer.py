import json
from openai import OpenAI
from src.agents.base_agent import BaseAgent
from src.core.config import settings, OPENROUTER_BASE_URL
from src.core.prompts import SYNTHESIZER_SYSTEM_PROMPT

class SynthesizerAgent(BaseAgent):
    def __init__(self):
        super().__init__(name="Response Synthesizer", description="Converts structured agent outputs into final response.")
        self.client = OpenAI(api_key=settings.openrouter_api_key, base_url=OPENROUTER_BASE_URL)

    def _build_prompt(self, user_query: str, tire_data: dict, context_data: dict, strategy_data: dict) -> str:
        return (
            f'User Query: "{user_query}"\n\n'
            f"--- Tyre Agent Output ---\n{json.dumps(tire_data, indent=2) if tire_data else 'Not available'}\n\n"
            f"--- Race Context Output ---\n{json.dumps(context_data, indent=2) if context_data else 'Not available'}\n\n"
            f"--- Strategy Agent Output ---\n{json.dumps(strategy_data, indent=2) if strategy_data else 'Not available'}\n\n"
            f"Now produce the final race engineer response."
        )

    def run(self, user_query: str, tire_data: dict = None, context_data: dict = None, strategy_data: dict = None) -> str:
        prompt = self._build_prompt(user_query, tire_data, context_data, strategy_data)
        try:
            response = self.client.chat.completions.create(
                model=settings.openrouter_model,
                messages=[
                    {"role": "system", "content": SYNTHESIZER_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"[Synthesizer] LLM call failed: {e}. Falling back to template response.")
            resp = f"Recommendation: **{strategy_data.get('primary_action', 'N/A')}**\n\n**Reasoning:**\n"
            if context_data:
                resp += f"- Gap to competitor: {context_data.get('gap_to_target')}s\n"
            if tire_data:
                resp += f"- Tyres: {tire_data.get('current_life')} laps old, status: {tire_data.get('pace_status')}\n"
            return resp


if __name__ == "__main__":
    agent = SynthesizerAgent()
    result = agent.run(
        user_query="Should we pit?",
        strategy_data={"primary_action": "Pit next lap to prevent undercut"},
        context_data={"gap_to_target": 1.2},
        tire_data={"current_life": 28, "pace_status": "cliff_approaching"}
    )
    print(result)
