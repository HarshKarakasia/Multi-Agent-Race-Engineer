import json
from openai import OpenAI
from src.agents.base_agent import BaseAgent
from src.core.schemas import OrchestratorRoutingDecision
from src.core.config import settings, OPENROUTER_BASE_URL
from src.core.prompts import ORCHESTRATOR_SYSTEM_PROMPT

class OrchestratorAgent(BaseAgent):
    def __init__(self):
        super().__init__(name="Orchestrator Agent", description="Routes user queries to the correct domain agents.")
        self.client = OpenAI(api_key=settings.openrouter_api_key, base_url=OPENROUTER_BASE_URL)

    def _build_prompt(self, user_query: str) -> str:
        return f'User Query: "{user_query}"'

    def run(self, user_query: str) -> OrchestratorRoutingDecision:
        prompt = self._build_prompt(user_query)
        try:
            response = self.client.chat.completions.create(
                model=settings.openrouter_model,
                messages=[
                    {"role": "system", "content": ORCHESTRATOR_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
            )
            raw = response.choices[0].message.content
            return OrchestratorRoutingDecision(**json.loads(raw))
        except Exception as e:
            print(f"[Orchestrator] LLM call failed: {e}. Falling back to heuristics.")
            q = user_query.lower()
            return OrchestratorRoutingDecision(
                requires_tire_analysis=any(k in q for k in ["tire", "compound", "deg", "hards", "mediums", "softs"]),
                requires_race_context=any(k in q for k in ["gap", "behind", "safety car", "flag", "ahead"]),
                requires_strategy=any(k in q for k in ["pit", "box", "undercut", "overcut", "strategy"]),
            )


if __name__ == "__main__":
    agent = OrchestratorAgent()
    query = "Verstappen is 1.2s behind Norris, tires are 28 laps old. Should we pit?"
    print(f"Query: {query}")
    result = agent.run(user_query=query)
    print(result.model_dump_json(indent=2))
