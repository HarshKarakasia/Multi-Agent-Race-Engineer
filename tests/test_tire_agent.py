"""
Phase 6: Tests for the Tire Agent.
Tests degradation logic against known historical patterns.
"""
import pytest
from src.agents.tire_agent import TireAgent
from src.core.schemas import TireAnalysisOutput

@pytest.fixture(scope="module")
def agent():
    return TireAgent()

TIRE_TEST_CASES = [
    ("Soft", 12),
    ("Medium", 18),
    ("Hard", 30),
]

@pytest.mark.parametrize("compound, life", TIRE_TEST_CASES)
def test_tire_agent_pace_status_is_valid_enum(agent, compound, life):
    """Tire Agent must always return a valid pace_status enum from the LLM."""
    result = agent.run(current_compound=compound, current_life=life)
    valid_statuses = {"optimal", "degrading", "cliff_approaching", "cliff_reached"}
    assert result.pace_status in valid_statuses, (
        f"Invalid pace_status '{result.pace_status}' returned by LLM."
    )

def test_tire_agent_soft_14_at_or_past_cliff(agent):
    """At 14 laps, Soft tyres are at or past the cliff — accept either state."""
    result = agent.run(current_compound="Soft", current_life=14)
    assert result.pace_status in ("cliff_approaching", "cliff_reached"), (
        f"Soft at 14 laps should be at or past cliff, got: {result.pace_status}"
    )

def test_tire_agent_returns_valid_schema(agent):
    """Tire Agent must return a valid TireAnalysisOutput."""
    result = agent.run(current_compound="Medium", current_life=15)
    assert isinstance(result, TireAnalysisOutput)
    assert result.current_life == 15
    assert result.current_compound == "Medium"
    assert result.pace_delta_to_next_compound is not None

def test_tire_agent_cliff_lap_is_reasonable(agent):
    """Estimated dropoff lap must be a positive integer."""
    result = agent.run(current_compound="Hard", current_life=10)
    assert result.estimated_dropoff_lap is None or result.estimated_dropoff_lap > 0
