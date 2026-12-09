import json
import re
from openai import OpenAI

from src.agents.base_agent import BaseAgent
from src.core.circuit_utils import CIRCUIT_ALIASES
from src.core.schemas import OrchestratorRoutingDecision
from src.core.config import settings, OPENROUTER_BASE_URL
from src.core.prompts import ORCHESTRATOR_SYSTEM_PROMPT


class OrchestratorAgent(BaseAgent):
    def __init__(self):
        super().__init__(name="Orchestrator Agent", description="Routes user queries to the correct domain agents.")
        self.client = OpenAI(api_key=settings.openrouter_api_key, base_url=OPENROUTER_BASE_URL)

    def _build_prompt(self, user_query: str) -> str:
        return f'User Query: "{user_query}"'

    def _heuristic_route(self, user_query: str) -> OrchestratorRoutingDecision:
        q = user_query.lower()

        circuit_name = None
        for alias in sorted(CIRCUIT_ALIASES.keys(), key=len, reverse=True):
            if re.search(rf"\b{re.escape(alias)}\b", q):
                circuit_name = alias
                break

        compound = None
        if "soft" in q:
            compound = "Soft"
        elif "medium" in q:
            compound = "Medium"
        elif "hard" in q:
            compound = "Hard"
        elif "inter" in q:
            compound = "Intermediate"
        elif "wet" in q:
            compound = "Wet"

        tire_age = None
        age_m = re.search(r"(\d+)[\s-]+laps?[\s-]+(?:old|in|on)\b", q)
        if age_m:
            tire_age = int(age_m.group(1))
        else:
            age_m2 = re.search(r"\b(\d+)[\s-]+laps?\b(?!\s*(?:remaining|left|to\s+go|total))", q)
            if age_m2:
                tire_age = int(age_m2.group(1))

        lap_m = re.search(r"\blap\s+(\d+)\b", q)
        lap_number = int(lap_m.group(1)) if lap_m else None

        gap_m = re.search(r"(\d+(?:\.\d+)?)\s*(?:s\b|sec(?:onds?)?\b)", q)
        gap_to_target = float(gap_m.group(1)) if gap_m else None

        track_status = None
        if "virtual safety car" in q or "vsc" in q:
            track_status = "vsc"
        elif "safety car" in q:
            track_status = "safety_car"
        elif "red flag" in q:
            track_status = "red"
        elif "yellow" in q:
            track_status = "yellow"
        elif "green" in q:
            track_status = "green"

        return OrchestratorRoutingDecision(
            requires_tire_analysis=any(
                k in q for k in ["tire", "tyre", "compound", "deg", "hard", "medium", "soft", "inter", "wet"]
            ),
            requires_race_context=any(
                k in q for k in ["gap", "behind", "safety car", "vsc", "flag", "ahead", "lap", "rain", "undercut", "overcut"]
            ),
            requires_strategy=any(
                k in q for k in ["pit", "box", "undercut", "overcut", "strategy", "extend", "what do we do", "should we", "safety car", "vsc"]
            ),
            circuit_name=circuit_name,
            lap_number=lap_number,
            tire_compound=compound,
            tire_age=tire_age,
            gap_to_target=gap_to_target,
            track_status=track_status,
        )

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
                temperature=0.0,
                seed=42,
            )
            raw = response.choices[0].message.content
            return OrchestratorRoutingDecision(**json.loads(raw))
        except Exception as e:
            print(f"[Orchestrator] LLM call failed: {e}. Falling back to heuristics.")
            return self._heuristic_route(user_query)


if __name__ == "__main__":
    agent = OrchestratorAgent()
    query = "Verstappen is 1.2s behind Norris, tires are 28 laps old. Should we pit?"
    print(f"Query: {query}")
    result = agent.run(user_query=query)
    print(result.model_dump_json(indent=2))
