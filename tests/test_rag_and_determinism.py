"""
Tests for deterministic TireAgent, RAG retrieval (playbooks + aggregated stats),
missing-data handling (no fabricated defaults), and extraction helpers.
"""
from src.agents.tire_agent import TireAgent
from src.agents.context_agent import RaceContextAgent
from src.rag.tire_retriever import TireRetriever
from src.rag.strategy_retriever import StrategyRetriever
from src.main import _extract_compound, _extract_tire_age, _extract_gap


def test_tire_retriever_returns_stats_and_playbook():
    retriever = TireRetriever()
    out = retriever.get_compound_data("Hard", circuit_name="monaco")
    assert "Circuit Historical HARD Stats" in out
    assert "Global Historical HARD Stats" in out
    assert "Tyre Mechanics Playbook" in out
    assert "Monaco Grand Prix" in out


def test_strategy_retriever_returns_pit_windows_and_sc_playbook():
    retriever = StrategyRetriever()
    out = retriever.get_stint_patterns(
        compound="Medium",
        stint_length=20,
        circuit_name="bahrain",
        track_status="safety_car",
        query_text="Safety car is out, should we pit?",
    )
    assert "Historical Circuit Pit Windows" in out
    assert "Bahrain Grand Prix" in out
    assert "Safety Car" in out


def test_tire_agent_is_deterministic_and_flags_missing_telemetry():
    agent = TireAgent()
    r1 = agent.run(current_compound="Hard", current_life=28, circuit_name="monaco")
    r2 = agent.run(current_compound="Hard", current_life=28, circuit_name="monaco")
    assert r1 == r2
    assert r1.pace_delta_is_estimated is True
    assert "live_lap_times" in r1.missing_telemetry


def test_tire_agent_abstains_when_inputs_missing():
    agent = TireAgent()
    res = agent.run(current_compound=None, current_life=None)
    assert res.pace_status == "unknown"
    assert res.estimated_dropoff_lap is None
    assert res.pace_delta_to_next_compound is None
    assert "current_compound" in res.missing_telemetry
    assert "current_life" in res.missing_telemetry


def test_context_agent_does_not_fabricate_missing_fields():
    agent = RaceContextAgent()
    res = agent.run(
        current_lap=None,
        total_laps=None,
        track_status_raw=None,
        telemetry_events=[],
        target_gap=None,
        circuit_name="silverstone",
        user_query=None,
    )
    assert res.lap_number is None
    assert res.total_laps == 52  # Known official race distance for Silverstone
    assert res.laps_remaining is None
    assert res.gap_to_target is None
    assert res.track_status == "unknown"
    assert "lap_number" in res.missing_context
    assert "gap_to_target" in res.missing_context
    assert "track_status" in res.missing_context


def test_extraction_helpers_do_not_invent_defaults():
    assert _extract_compound("Should we pit under safety car?") is None
    assert _extract_tire_age("We are on lap 45 with 12 laps remaining") is None
    assert _extract_tire_age("Tires are 28 laps old") == 28
    assert _extract_gap("15 softs on lap 20") is None
    assert _extract_gap("Norris is 0.8s ahead") == 0.8


def test_circuits_db_and_fastf1_metrics_cover_24_circuits():
    import json
    with open("data/circuits_db.json", "r", encoding="utf-8") as f:
        circuits = json.load(f)
    with open("data/historical/circuit_compound_metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    assert len(circuits) == 24
    assert len(metrics) == 24
    assert "spa" in circuits and "suzuka" in circuits and "interlagos" in circuits
    assert circuits["monaco"]["total_laps"] == 78
    assert metrics["bahrain"]["compounds"]["medium"]["median_deg_s_per_lap"] is not None


def test_tire_agent_uses_circuit_fastf1_deg_rate():
    agent = TireAgent()
    bahrain = agent.run(current_compound="Medium", current_life=12, circuit_name="bahrain")
    monaco = agent.run(current_compound="Medium", current_life=12, circuit_name="monaco")
    assert "FastF1 deg=" in (bahrain.data_basis or "")
    assert "FastF1 deg=" in (monaco.data_basis or "")
    assert bahrain.estimated_dropoff_lap < monaco.estimated_dropoff_lap

