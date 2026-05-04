import json
from typing import List
from src.agents.base_agent import BaseAgent
from src.core.schemas import RaceContextOutput

class RaceContextAgent(BaseAgent):
    """
    The Race Context Agent interprets the overall race state including
    laps, track conditions, flags, and anomalies (e.g., losing pace).
    """
    
    def __init__(self):
        super().__init__(
            name="Race Context Agent", 
            description="Interprets live timing, telemetry, and track status."
        )

    def _build_prompt(self, current_lap: int, total_laps: int, track_status_raw: str, telemetry_events: List[str]) -> str:
        return f"""
        You are the Race Context Engineer for the GenAI Race Engineer.
        Summarize the current state of the race:
        
        - Current Lap: {current_lap} of {total_laps}
        - Track Status Messages: {track_status_raw}
        - Recent Telemetry Events: {json.dumps(telemetry_events)}
        
        Determine:
        1. The laps remaining.
        2. The primary track status ('green', 'yellow', 'safety_car', 'vsc', 'red').
        3. Any critical anomalies (e.g., drivers losing pace, weather changes).
        
        Output must match the RaceContextOutput schema.
        """

    def run(self, current_lap: int, total_laps: int, track_status_raw: str, telemetry_events: List[str], target_gap: float, circuit_name: str = None, mock_llm_response: dict = None) -> RaceContextOutput:
        """
        Executes the Race Context Agent logic.
        """
        # Load circuit metadata if provided
        circuit_metadata = None
        if circuit_name:
            try:
                with open("data/circuits_db.json", "r") as f:
                    db = json.load(f)
                    # Simple fuzzy match (e.g. 'monaco' matches 'monaco')
                    cn_lower = circuit_name.lower()
                    if cn_lower in db:
                        from src.core.schemas import CircuitMetadata
                        circuit_metadata = CircuitMetadata(**db[cn_lower])
            except (FileNotFoundError, json.JSONDecodeError) as e:
                print(f"[RaceContextAgent] Warning: Could not load circuit metadata for '{circuit_name}': {e}")

        prompt = self._build_prompt(current_lap, total_laps, track_status_raw, telemetry_events)
        
        if mock_llm_response:
            return RaceContextOutput(**mock_llm_response)
            
        # Basic heuristic logic for local testing (mocking LLM processing)
        track_status_lower = track_status_raw.lower()
        if "safety car" in track_status_lower and "virtual" not in track_status_lower:
            status = "safety_car"
        elif "vsc" in track_status_lower or "virtual safety car" in track_status_lower:
            status = "vsc"
        elif "red flag" in track_status_lower:
            status = "red"
        elif "yellow" in track_status_lower:
            status = "yellow"
        else:
            status = "green"
            
        # Extract anomalies from raw events
        anomalies = []
        for event in telemetry_events:
            event_lower = event.lower()
            if any(kw in event_lower for kw in ["slow", "drop", "rain", "puncture", "damage"]):
                anomalies.append(event)
                
        decision = RaceContextOutput(
            lap_number=current_lap,
            laps_remaining=total_laps - current_lap,
            gap_to_target=target_gap,
            track_status=status,
            anomalies=anomalies,
            circuit_metadata=circuit_metadata
        )
        return decision

if __name__ == "__main__":
    # Test the Context Agent
    context_agent = RaceContextAgent()
    
    print(f"--- Testing Race Context Agent ---")
    
    events = [
        "Car 4 is dropping 0.5s per sector",
        "Light rain reported at Turn 4",
        "Driver 16 box box"
    ]
    
    analysis = context_agent.run(
        current_lap=45,
        total_laps=53,
        track_status_raw="Virtual Safety Car Deployed",
        telemetry_events=events,
        target_gap=2.5
    )
    
    print(f"Context Output:\n{analysis.model_dump_json(indent=2)}")
