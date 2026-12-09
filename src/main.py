import os
import re
import sys
from typing import Optional

# Add the project root to sys.path so imports work regardless of how the script is called
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agents.orchestrator import OrchestratorAgent
from src.agents.tire_agent import TireAgent
from src.agents.context_agent import RaceContextAgent
from src.agents.strategy_agent import StrategyAgent
from src.agents.synthesizer import SynthesizerAgent
from src.core.circuit_utils import load_circuit_metadata
from src.core.predefined_responses import check_predefined_responses


def run_multi_agent_race_engineer(
    user_query: str,
    telemetry_overrides: Optional[dict] = None,
):
    print(f"\n[USER]: {user_query}")
    print("-" * 60)

    # 0. Predefined Response / Intent Override Layer
    predefined_response = check_predefined_responses(user_query)
    if predefined_response:
        print(f"[MULTI-AGENT RACE ENGINEER]:\n{predefined_response}\n")
        return predefined_response

    overrides = telemetry_overrides or {}

    # 1. Orchestration — route & extract explicit entities (without guessing defaults)
    orchestrator = OrchestratorAgent()
    print("[SYSTEM] Thinking... (Routing request)")
    routing = orchestrator.run(user_query)

    effective_circuit = overrides.get("circuit_name") or routing.circuit_name
    circuit_metadata_dict = load_circuit_metadata(effective_circuit)

    effective_compound = (
        overrides.get("tire_compound")
        if overrides.get("tire_compound") is not None
        else (routing.tire_compound if routing.tire_compound is not None else _extract_compound(user_query))
    )
    effective_lap = overrides.get("lap_number") if overrides.get("lap_number") is not None else routing.lap_number
    effective_total_laps = (
        overrides.get("total_laps")
        if overrides.get("total_laps") is not None
        else (
            routing.total_laps
            if routing.total_laps is not None
            else (circuit_metadata_dict.get("total_laps") if circuit_metadata_dict else None)
        )
    )

    # Ensure tire & context run if sidebar explicitly supplied them
    run_tire = routing.requires_tire_analysis or (effective_compound is not None)
    run_context = routing.requires_race_context or routing.requires_strategy or (effective_lap is not None) or (effective_circuit is not None)

    tire_data = None
    context_data = None

    # 2. Tire Analysis (deterministic historical/FastF1 stats; returns missing_telemetry if inputs absent)
    if run_tire:
        print("[SYSTEM] Waking up Tire Agent...")
        tire_agent = TireAgent()
        life = routing.tire_age if routing.tire_age is not None else _extract_tire_age(user_query)
        tire_output = tire_agent.run(
            current_compound=effective_compound,
            current_life=life,
            circuit_metadata=circuit_metadata_dict,
            circuit_name=effective_circuit,
        )
        tire_data = tire_output.model_dump()

    # 3. Race Context Gathering
    if run_context:
        print("[SYSTEM] Waking up Race Context Agent...")
        context_agent = RaceContextAgent()
        gap = routing.gap_to_target if routing.gap_to_target is not None else _extract_gap(user_query)
        context_output = context_agent.run(
            current_lap=effective_lap,
            total_laps=effective_total_laps,
            track_status_raw=routing.track_status,
            telemetry_events=routing.telemetry_events,
            target_gap=gap,
            circuit_name=effective_circuit,
            user_query=user_query,
        )
        context_data = context_output.model_dump()

    # 4. Strategy Formulation (runs whenever strategy is required, even if tire_data is absent)
    strategy_data = None
    if routing.requires_strategy:
        print("[SYSTEM] Waking up Strategy Agent...")
        strategy_agent = StrategyAgent()
        pit_loss = circuit_metadata_dict.get("pit_lane_time_loss") if circuit_metadata_dict else None
        gap_to_competitor = context_data.get("gap_to_target") if context_data else None

        strategy_output = strategy_agent.run(
            gap_to_competitor=gap_to_competitor,
            pit_loss_time=pit_loss,
            tire_analysis=tire_data,
            circuit_metadata=circuit_metadata_dict,
            context_data=context_data,
            circuit_name=effective_circuit,
            user_query=user_query,
        )
        strategy_data = strategy_output.model_dump()

    # 5. Synthesis
    print("[SYSTEM] Waking up Synthesizer Agent to finalize response...\n")
    synthesizer = SynthesizerAgent()
    final_response = synthesizer.run(
        user_query=user_query,
        tire_data=tire_data,
        context_data=context_data,
        strategy_data=strategy_data,
        circuit_metadata=circuit_metadata_dict,
    )

    print("-" * 60)
    print(f"[MULTI-AGENT RACE ENGINEER]:\n{final_response}\n")
    return final_response


# ---- Extraction helpers (return None when omitted; never fabricate defaults) ----
def _extract_compound(query: str) -> Optional[str]:
    q = query.lower()
    if "soft" in q:
        return "Soft"
    if "medium" in q:
        return "Medium"
    if "hard" in q:
        return "Hard"
    if "inter" in q:
        return "Intermediate"
    if "wet" in q:
        return "Wet"
    return None


def _extract_tire_age(query: str) -> Optional[int]:
    m = re.search(r"(\d+)[\s-]+laps?[\s-]+(?:old|in|on)\b", query, re.IGNORECASE)
    if m:
        return int(m.group(1))
    m2 = re.search(r"\b(\d+)[\s-]+laps?\b(?!\s*(?:remaining|left|to\s+go|total))", query, re.IGNORECASE)
    return int(m2.group(1)) if m2 else None


def _extract_gap(query: str) -> Optional[float]:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:s\b|sec(?:onds?)?\b)", query, re.IGNORECASE)
    return float(m.group(1)) if m else None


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
