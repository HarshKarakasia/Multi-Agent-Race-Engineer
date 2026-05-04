"""
Phase 6: End-to-end tests for the Synthesizer Agent.
Tests that the final response is coherent given structured inputs.
"""
import pytest
from src.agents.synthesizer import SynthesizerAgent

@pytest.fixture(scope="module")
def agent():
    return SynthesizerAgent()

SYNTHESIS_TEST_CASES = [
    {
        "query": "Should we pit?",
        "tire_data": {"current_compound": "Hard", "current_life": 28, "pace_status": "cliff_approaching",
                      "estimated_dropoff_lap": 30, "pace_delta_to_next_compound": -2.5},
        "context_data": {"lap_number": 45, "laps_remaining": 8, "gap_to_target": 1.2,
                         "track_status": "green", "anomalies": []},
        "strategy_data": {"primary_action": "Pit next lap to prevent undercut",
                          "risk_level": "Medium", "reasoning_tags": ["tire_cliff_imminent", "undercut_defense"]},
        "must_contain_keywords": ["undercut"],
    },
    {
        "query": "Safety car is out. Should we box?",
        "tire_data": {"current_compound": "Medium", "current_life": 20, "pace_status": "degrading",
                      "estimated_dropoff_lap": 25, "pace_delta_to_next_compound": -1.8},
        "context_data": {"lap_number": 30, "laps_remaining": 23, "gap_to_target": 5.0,
                         "track_status": "safety_car", "anomalies": []},
        "strategy_data": {"primary_action": "Box under Safety Car",
                          "risk_level": "Low", "reasoning_tags": ["safety_car_window", "free_pit_stop"]},
        "must_contain_keywords": ["safety"],
    },
]

@pytest.mark.parametrize("case", SYNTHESIS_TEST_CASES)
def test_synthesizer_response_not_empty(agent, case):
    """Synthesizer must always return a non-empty string."""
    result = agent.run(
        user_query=case["query"],
        tire_data=case["tire_data"],
        context_data=case["context_data"],
        strategy_data=case["strategy_data"],
    )
    assert isinstance(result, str)
    assert len(result.strip()) > 20, "Response is too short to be meaningful"

@pytest.mark.parametrize("case", SYNTHESIS_TEST_CASES)
def test_synthesizer_contains_strategy_keywords(agent, case):
    """Synthesizer response must reference the strategy action in some form."""
    result = agent.run(
        user_query=case["query"],
        tire_data=case["tire_data"],
        context_data=case["context_data"],
        strategy_data=case["strategy_data"],
    )
    result_lower = result.lower()
    for kw in case["must_contain_keywords"]:
        assert kw in result_lower, (
            f"Expected keyword '{kw}' in response but not found.\nResponse: {result}"
        )
