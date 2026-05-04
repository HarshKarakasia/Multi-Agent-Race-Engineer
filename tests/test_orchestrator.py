"""
Phase 6: Tests for the Orchestrator Agent.
Tests routing decisions across a range of race scenarios.
"""
import pytest
from src.agents.orchestrator import OrchestratorAgent

@pytest.fixture(scope="module")
def agent():
    return OrchestratorAgent()

ROUTING_TEST_CASES = [
    (
        "The hard tires are 28 laps old and losing grip. Should we pit?",
        {"requires_tire_analysis": True, "requires_strategy": True}
    ),
    (
        "There's a safety car deployed. What do we do?",
        {"requires_race_context": True, "requires_strategy": True}
    ),
    (
        "Norris is 0.8s ahead. Can we undercut him?",
        {"requires_race_context": True, "requires_strategy": True}
    ),
    (
        "What compound should we go to next?",
        {"requires_tire_analysis": True}
    ),
    (
        "We're on mediums, 15 laps in, gap to Hamilton is 3s. Extend or pit?",
        {"requires_tire_analysis": True, "requires_race_context": True, "requires_strategy": True}
    ),
]

@pytest.mark.parametrize("query, expected_flags", ROUTING_TEST_CASES)
def test_orchestrator_routing(agent, query, expected_flags):
    """Orchestrator must set expected flags to True for each scenario."""
    decision = agent.run(user_query=query)
    for field, expected_value in expected_flags.items():
        actual = getattr(decision, field)
        assert actual == expected_value, (
            f"Query: '{query}'\n"
            f"Expected {field}={expected_value}, got {actual}"
        )

def test_orchestrator_returns_valid_schema(agent):
    """Orchestrator must always return a valid OrchestratorRoutingDecision."""
    from src.core.schemas import OrchestratorRoutingDecision
    result = agent.run(user_query="Should we box Verstappen?")
    assert isinstance(result, OrchestratorRoutingDecision)
    assert isinstance(result.requires_tire_analysis, bool)
    assert isinstance(result.requires_race_context, bool)
    assert isinstance(result.requires_strategy, bool)
