from pydantic import BaseModel, Field
from typing import List, Optional, Literal

# --- Orchestrator Schemas ---
class OrchestratorRoutingDecision(BaseModel):
    requires_tire_analysis: bool = Field(description="Whether the query requires analyzing tire degradation or pace deltas.")
    requires_race_context: bool = Field(description="Whether the query requires fetching live timing or track status.")
    requires_strategy: bool = Field(description="Whether the query requires strategic decision-making like pit windows.")
    circuit_name: Optional[str] = Field(default=None, description="The specific race circuit mentioned in the query (e.g., 'monaco', 'bahrain')")
    lap_number: Optional[int] = Field(default=None, description="The current lap number mentioned")
    tire_compound: Optional[str] = Field(default=None, description="The tire compound mentioned (e.g., 'Soft', 'Medium', 'Hard')")
    tire_age: Optional[int] = Field(default=None, description="The age/laps on the current tires mentioned")

# --- Race Context Agent Schemas ---
class CircuitMetadata(BaseModel):
    track_type: str
    overtaking_difficulty: str
    degradation_level: str
    pit_lane_time_loss: float
    typical_strategy: str
    tactical_bias: str

class RaceContextOutput(BaseModel):
    lap_number: int
    laps_remaining: int
    gap_to_target: float = Field(description="Gap to the target competitor in seconds")
    track_status: Literal["green", "yellow", "safety_car", "vsc", "red"]
    anomalies: List[str] = Field(default_factory=list, description="Any detected anomalies, e.g., 'car_4_losing_pace'")
    circuit_metadata: Optional[CircuitMetadata] = Field(default=None, description="Detailed track characteristics if a circuit was identified")

# --- Tire Agent Schemas ---
class TireAnalysisOutput(BaseModel):
    current_compound: str
    current_life: int
    estimated_dropoff_lap: Optional[int] = Field(description="The lap number where the tire cliff is expected")
    pace_status: Literal["optimal", "degrading", "cliff_approaching", "cliff_reached"]
    pace_delta_to_next_compound: float = Field(default=-1.5, description="Expected pace delta if switching to the alternate compound")

# --- Strategy Agent Schemas ---
class StrategyRecommendationOutput(BaseModel):
    primary_action: str = Field(description="The main recommendation, e.g., 'Pit next lap'")
    risk_level: Literal["Low", "Medium", "High"]
    reasoning_tags: List[str] = Field(description="Tags indicating the reason for the decision, e.g., 'undercut_threat'")
