import json
from typing import List, Optional
from openai import OpenAI

from src.agents.base_agent import BaseAgent
from src.core.circuit_utils import load_circuit_metadata, resolve_circuit
from src.core.config import settings, OPENROUTER_BASE_URL
from src.core.prompts import RACE_CONTEXT_SYSTEM_PROMPT
from src.core.schemas import CircuitMetadata, RaceContextOutput


class RaceContextAgent(BaseAgent):
    """
    The Race Context Agent extracts and interprets the overall race state including
    laps, track conditions, flags, gaps, and anomalies without fabricating missing fields.
    """

    def __init__(self):
        super().__init__(
            name="Race Context Agent",
            description="Interprets live timing, telemetry, and track status.",
        )
        self.client = OpenAI(api_key=settings.openrouter_api_key, base_url=OPENROUTER_BASE_URL)

    def _build_prompt(
        self,
        current_lap: Optional[int],
        total_laps: Optional[int],
        track_status_raw: Optional[str],
        telemetry_events: List[str],
        target_gap: Optional[float] = None,
        user_query: Optional[str] = None,
    ) -> str:
        return (
            f"User Query: {json.dumps(user_query) if user_query else 'Not provided'}\n"
            f"Provided Inputs:\n"
            f"- Current Lap: {current_lap}\n"
            f"- Total Laps: {total_laps}\n"
            f"- Gap to Target (s): {target_gap}\n"
            f"- Track Status Raw: {track_status_raw}\n"
            f"- Telemetry Events: {json.dumps(telemetry_events)}\n\n"
            f"Extract RaceContextOutput JSON strictly from what is explicitly stated above. "
            f"Use null for unmentioned numbers and 'unknown' for unmentioned track_status."
        )

    def _heuristic_extract(
        self,
        current_lap: Optional[int],
        total_laps: Optional[int],
        track_status_raw: Optional[str],
        telemetry_events: List[str],
        target_gap: Optional[float],
        user_query: Optional[str],
        circuit_metadata: Optional[CircuitMetadata],
    ) -> RaceContextOutput:
        combined = " ".join([track_status_raw or "", user_query or ""]).lower()
        if "virtual safety car" in combined or "vsc" in combined:
            status = "vsc"
        elif "safety car" in combined or " sc " in f" {combined} ":
            status = "safety_car"
        elif "red flag" in combined:
            status = "red"
        elif "yellow" in combined:
            status = "yellow"
        elif "green" in combined:
            status = "green"
        else:
            status = "unknown"

        anomalies = []
        for event in telemetry_events:
            if any(kw in event.lower() for kw in ["slow", "drop", "rain", "puncture", "damage", "wet", "overheat"]):
                anomalies.append(event)
        if user_query:
            q_lower = user_query.lower()
            if "rain" in q_lower and not any("rain" in a.lower() for a in anomalies):
                anomalies.append("rain_reported")
            if any(k in q_lower for k in ("losing pace", "losing grip", "dropping")):
                anomalies.append("pace_loss_reported")

        laps_remaining = (total_laps - current_lap) if (current_lap is not None and total_laps is not None) else None

        missing = []
        if current_lap is None:
            missing.append("lap_number")
        if total_laps is None:
            missing.append("total_laps")
        if target_gap is None:
            missing.append("gap_to_target")
        if status == "unknown":
            missing.append("track_status")

        return RaceContextOutput(
            lap_number=current_lap,
            total_laps=total_laps,
            laps_remaining=laps_remaining,
            gap_to_target=target_gap,
            track_status=status,
            anomalies=anomalies,
            missing_context=missing,
            circuit_metadata=circuit_metadata,
        )

    def run(
        self,
        current_lap: Optional[int] = None,
        total_laps: Optional[int] = None,
        track_status_raw: Optional[str] = None,
        telemetry_events: Optional[List[str]] = None,
        target_gap: Optional[float] = None,
        circuit_name: Optional[str] = None,
        user_query: Optional[str] = None,
        mock_llm_response: Optional[dict] = None,
    ) -> RaceContextOutput:
        """Executes the Race Context Agent logic deterministically."""
        events = telemetry_events or []

        raw_meta = load_circuit_metadata(circuit_name)
        circuit_metadata = CircuitMetadata(**raw_meta) if raw_meta else None

        # Fill official race distance from circuit_utils if circuit is known and total_laps wasn't provided
        if total_laps is None and circuit_name:
            _, _, known_total_laps = resolve_circuit(circuit_name)
            if known_total_laps is not None:
                total_laps = known_total_laps

        if mock_llm_response:
            return RaceContextOutput(**mock_llm_response)

        # Use deterministic LLM extraction when parsing an unstructured user_query
        if user_query:
            prompt = self._build_prompt(
                current_lap=current_lap,
                total_laps=total_laps,
                track_status_raw=track_status_raw,
                telemetry_events=events,
                target_gap=target_gap,
                user_query=user_query,
            )
            try:
                response = self.client.chat.completions.create(
                    model=settings.openrouter_model,
                    messages=[
                        {"role": "system", "content": RACE_CONTEXT_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.0,
                    seed=42,
                )
                raw = json.loads(response.choices[0].message.content)
                raw["circuit_metadata"] = circuit_metadata.model_dump() if circuit_metadata else None
                parsed = RaceContextOutput(**raw)
                # Ensure laps_remaining stays consistent if both lap_number and total_laps exist
                if parsed.lap_number is not None and parsed.total_laps is not None:
                    parsed.laps_remaining = parsed.total_laps - parsed.lap_number
                return parsed
            except Exception as e:
                print(f"[RaceContextAgent] LLM call failed: {e}. Falling back to heuristics.")

        return self._heuristic_extract(
            current_lap=current_lap,
            total_laps=total_laps,
            track_status_raw=track_status_raw,
            telemetry_events=events,
            target_gap=target_gap,
            user_query=user_query,
            circuit_metadata=circuit_metadata,
        )


if __name__ == "__main__":
    context_agent = RaceContextAgent()
    events = ["Car 4 is dropping 0.5s per sector", "Light rain reported at Turn 4"]
    analysis = context_agent.run(
        current_lap=45,
        total_laps=53,
        track_status_raw="Virtual Safety Car Deployed",
        telemetry_events=events,
        target_gap=2.5,
    )
    print(f"Context Output:\n{analysis.model_dump_json(indent=2)}")
