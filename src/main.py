import sys
import os
# Add the project root to sys.path so imports work regardless of how the script is called
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agents.orchestrator import OrchestratorAgent
from src.agents.tire_agent import TireAgent
from src.agents.context_agent import RaceContextAgent
from src.agents.strategy_agent import StrategyAgent
from src.agents.synthesizer import SynthesizerAgent
from src.core.predefined_responses import check_predefined_responses


def run_multi_agent_race_engineer(user_query: str):
    print(f"\n[USER]: {user_query}")
    print("-" * 60)

    # 0. Predefined Response / Intent Override Layer
    predefined_response = check_predefined_responses(user_query)
    if predefined_response:
        print(f"[MULTI-AGENT RACE ENGINEER]:\n{predefined_response}\n")
        return predefined_response

    # 1. Orchestration — route the query
    orchestrator = OrchestratorAgent()
    print("[SYSTEM] Thinking... (Routing request)")
    routing = orchestrator.run(user_query)

    tire_data = None
    context_data = None
    circuit_metadata_dict = None

    if routing.circuit_name:
        try:
            import json
            with open("data/circuits_db.json", "r") as f:
                db = json.load(f)
                if routing.circuit_name.lower() in db:
                    circuit_metadata_dict = db[routing.circuit_name.lower()]
        except Exception as e:
            print(f"[SYSTEM] Warning: Could not load circuit metadata for {routing.circuit_name}")

    # 2. Parallel Context Gathering
    if routing.requires_tire_analysis:
        print("[SYSTEM] Waking up Tire Agent...")
        tire_agent = TireAgent()
        # Use extracted entities from Orchestrator (falling back to heuristics if null)
        compound = routing.tire_compound or _extract_compound(user_query)
        life     = routing.tire_age or _extract_tire_age(user_query)
        tire_output = tire_agent.run(
            current_compound=compound, 
            current_life=life,
            circuit_metadata=circuit_metadata_dict
        )
        tire_data = tire_output.model_dump()

    if routing.requires_race_context:
        print("[SYSTEM] Waking up Race Context Agent...")
        context_agent = RaceContextAgent()
        gap  = _extract_gap(user_query)
        current_lap = routing.lap_number or 1
        context_output = context_agent.run(
            current_lap=current_lap, total_laps=50,
            track_status_raw="Green",
            telemetry_events=[],
            target_gap=gap,
            circuit_name=routing.circuit_name
        )
        context_data = context_output.model_dump()

    # 3. Strategy Formulation
    strategy_data = None
    if routing.requires_strategy and tire_data:
        print("[SYSTEM] Waking up Strategy Agent...")
        strategy_agent = StrategyAgent()
        # If we have circuit metadata, use its pit loss, otherwise default to 22.0
        pit_loss = circuit_metadata_dict.get("pit_lane_time_loss", 22.0) if circuit_metadata_dict else 22.0
        
        strategy_output = strategy_agent.run(
            gap_to_competitor=context_data.get("gap_to_target", 5.0) if context_data else 5.0,
            pit_loss_time=pit_loss,
            tire_analysis=tire_data,
            circuit_metadata=circuit_metadata_dict
        )
        strategy_data = strategy_output.model_dump()

    # 4. Synthesis
    print("[SYSTEM] Waking up Synthesizer Agent to finalize response...\n")
    synthesizer = SynthesizerAgent()
    final_response = synthesizer.run(
        user_query=user_query,
        tire_data=tire_data,
        context_data=context_data,
        strategy_data=strategy_data
    )

    print("-" * 60)
    print(f"[MULTI-AGENT RACE ENGINEER]:\n{final_response}\n")
    return final_response


# ---- Simple extraction helpers (heuristic, replaced by LLM in full prod) ----
def _extract_compound(query: str) -> str:
    q = query.lower()
    if "soft"   in q: return "Soft"
    if "medium" in q: return "Medium"
    if "hard"   in q: return "Hard"
    return "Medium"  # safe default

def _extract_tire_age(query: str) -> int:
    import re
    m = re.search(r"(\d+)\s*lap", query, re.IGNORECASE)
    return int(m.group(1)) if m else 20

def _extract_gap(query: str) -> float:
    import re
    m = re.search(r"([\d.]+)\s*s", query, re.IGNORECASE)
    return float(m.group(1)) if m else 3.0


if __name__ == "__main__":
    print("=" * 60)
    print("   Multi-Agent Race Engineer — Decision Support System")
    print("=" * 60)
    print("Type your race situation and press Enter.")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession ended.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q", "bye"):
            print("Session ended.")
            break

        run_multi_agent_race_engineer(user_input)
