from pydantic import BaseModel, Field
from typing import List, Optional, Literal


# --- Orchestrator Schemas ---
class OrchestratorRoutingDecision(BaseModel):
    requires_tire_analysis: bool = Field(description="Whether the query requires analyzing tire degradation or pace deltas.")
    requires_race_context: bool = Field(description="Whether the query requires fetching live timing, gaps, or track status.")
    requires_strategy: bool = Field(description="Whether the query requires strategic decision-making like pit windows.")
    circuit_name: Optional[str] = Field(default=None, description="The specific race circuit mentioned in the query (e.g., 'monaco', 'bahrain')")
    lap_number: Optional[int] = Field(default=None, description="The current lap number explicitly mentioned, or null")
    total_laps: Optional[int] = Field(default=None, description="Total race laps if explicitly mentioned, or null")
    tire_compound: Optional[str] = Field(default=None, description="The tire compound explicitly mentioned (e.g., 'Soft', 'Medium', 'Hard', 'Intermediate', 'Wet'), or null")
    tire_age: Optional[int] = Field(default=None, description="The age/laps on the current tires explicitly mentioned, or null")
    gap_to_target: Optional[float] = Field(default=None, description="Gap in seconds to target competitor if explicitly mentioned, or null")
    track_status: Optional[Literal["green", "yellow", "safety_car", "vsc", "red"]] = Field(
        default=None,
        description="Track status if explicitly mentioned ('green', 'yellow', 'safety_car', 'vsc', 'red'), otherwise null",
    )
    telemetry_events: List[str] = Field(default_factory=list, description="Explicit race events mentioned (e.g., 'light rain', 'losing pace', 'damage')")


# --- Race Context Agent Schemas ---
class CircuitMetadata(BaseModel):
    track_type: str
    overtaking_difficulty: str
    degradation_level: str
    pit_lane_time_loss: float
    typical_strategy: str
    tactical_bias: str


class RaceContextOutput(BaseModel):
    lap_number: Optional[int] = Field(default=None, description="Current lap if known, otherwise null")
    total_laps: Optional[int] = Field(default=None, description="Total race laps if known, otherwise null")
    laps_remaining: Optional[int] = Field(default=None, description="Remaining laps if both lap_number and total_laps are known")
    gap_to_target: Optional[float] = Field(default=None, description="Gap to the target competitor in seconds if provided, otherwise null")
    track_status: Literal["green", "yellow", "safety_car", "vsc", "red", "unknown"] = "unknown"
    anomalies: List[str] = Field(default_factory=list, description="Any detected anomalies, e.g., 'car_4_losing_pace', 'rain'")
    missing_context: List[str] = Field(default_factory=list, description="Context fields not provided by telemetry/user query")
    circuit_metadata: Optional[CircuitMetadata] = Field(default=None, description="Detailed track characteristics if a circuit was identified")


# --- Tire Agent Schemas ---
class TireAnalysisOutput(BaseModel):
    current_compound: Optional[str] = None
    current_life: Optional[int] = None
    estimated_dropoff_lap: Optional[int] = Field(default=None, description="Historical/circuit-adjusted expected dropoff lap, or null if insufficient input")
    pace_status: Literal["optimal", "degrading", "cliff_approaching", "cliff_reached", "unknown"] = "unknown"
    pace_delta_to_next_compound: Optional[float] = Field(
        default=None,
        description="Expected pace delta vs fresh tyres based on playbook/historical ranges, or null if unknown",
    )
    pace_delta_is_estimated: bool = Field(
        default=True,
        description="True when pace delta is derived from playbook/historical baselines rather than live lap-time telemetry",
    )
    data_basis: Optional[str] = Field(default=None, description="Summary of historical sample or playbook rule used")
    missing_telemetry: List[str] = Field(default_factory=list, description="Live telemetry fields absent from input")


# --- Strategy Agent Schemas ---
class StrategyRecommendationOutput(BaseModel):
    primary_action: str = Field(description="The main recommendation, e.g., 'Pit next lap', or a conditional call noting missing info")
    risk_level: Literal["Low", "Medium", "High"]
    reasoning_tags: List[str] = Field(description="Tags indicating the reason for the decision, e.g., 'undercut_threat'")
    missing_inputs: List[str] = Field(default_factory=list, description="Critical inputs missing when making the decision")
    confidence: Literal["High", "Medium", "Low"] = "Medium"
