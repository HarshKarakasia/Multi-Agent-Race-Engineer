import json
import os
from typing import Dict, Optional, Tuple
import pandas as pd

from src.agents.base_agent import BaseAgent
from src.core.circuit_utils import resolve_circuit
from src.core.schemas import TireAnalysisOutput
from src.rag.tire_retriever import TireRetriever

CSV_PATH = "data/historical/stints.csv"
METRICS_PATH = "data/historical/circuit_compound_metrics.json"
MIN_REPRESENTATIVE_STINT_LAPS = 3

# Playbook-grounded compound pace offsets & linear wear baseline (data/playbooks/tire_mechanics.md)
DEFAULT_CLIFF_LAPS = {"soft": 15, "medium": 21, "hard": 29, "intermediate": 18, "wet": 12}
COMPOUND_SWITCH_GAIN = {"soft": -0.3, "medium": -0.8, "hard": -1.3, "intermediate": -1.0, "wet": -1.5}
DEFAULT_LINEAR_WEAR_PER_LAP = 0.08
CLIFF_PENALTY_GAIN = -2.0


def _load_stint_stats(csv_path: str = CSV_PATH) -> Tuple[Dict[str, dict], Dict[Tuple[str, str], dict]]:
    """
    Computes deterministic per-compound and per-(race, compound) stint statistics from stints.csv.
    Filters out <3 lap outliers (lap-1 incidents / red flags).
    """
    if not os.path.exists(csv_path):
        return {}, {}

    df = pd.read_csv(csv_path)
    df = df[df["Compound"].notna() & (df["Compound"] != "None")].copy()
    df["Len"] = df["EndLap"] - df["StartLap"] + 1
    df = df[df["Len"] >= MIN_REPRESENTATIVE_STINT_LAPS].copy()
    df["CompLower"] = df["Compound"].str.lower()

    global_stats: Dict[str, dict] = {}
    for comp, grp in df.groupby("CompLower"):
        lens = grp["Len"]
        global_stats[comp] = {
            "count": int(len(lens)),
            "median": float(lens.median()),
            "p75": float(lens.quantile(0.75)),
            "max": int(lens.max()),
        }

    circuit_stats: Dict[Tuple[str, str], dict] = {}
    for (race, comp), grp in df.groupby(["Race", "CompLower"]):
        lens = grp["Len"]
        circuit_stats[(race, comp)] = {
            "count": int(len(lens)),
            "median": float(lens.median()),
            "p75": float(lens.quantile(0.75)),
            "max": int(lens.max()),
        }

    return global_stats, circuit_stats


def _load_circuit_metrics(metrics_path: str = METRICS_PATH) -> Dict[str, dict]:
    """Loads FastF1-extracted per-circuit degradation slopes and pace deltas."""
    if not os.path.exists(metrics_path):
        return {}
    try:
        with open(metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


class TireAgent(BaseAgent):
    """
    Deterministic statistical + FastF1-grounded Tire Analyst.
    Computes dropoff windows, degradation rates (s/lap), and pace deltas directly from
    2022-2023 FastF1 circuit metrics, historical stints.csv, and circuit degradation metadata.
    """
    _global_stats: Optional[Dict[str, dict]] = None
    _circuit_stats: Optional[Dict[Tuple[str, str], dict]] = None
    _circuit_metrics: Optional[Dict[str, dict]] = None

    def __init__(self):
        super().__init__(
            name="Tire Agent",
            description="Computes deterministic tire degradation windows from historical stints and FastF1 metrics.",
        )
        self.retriever = TireRetriever()
        if TireAgent._global_stats is None or TireAgent._circuit_stats is None:
            TireAgent._global_stats, TireAgent._circuit_stats = _load_stint_stats()
        if TireAgent._circuit_metrics is None:
            TireAgent._circuit_metrics = _load_circuit_metrics()

    def _build_prompt(self, current_compound: str, current_life: int, rag_context: str, circuit_metadata: dict = None) -> str:
        return (
            f"Compound={current_compound}, Life={current_life}, "
            f"CircuitMeta={circuit_metadata}\n{rag_context}"
        )

    def _compute_dropoff_lap(
        self,
        compound_lower: str,
        circuit_name: Optional[str],
        circuit_metadata: Optional[dict],
    ) -> Tuple[int, str]:
        """Computes historical dropoff lap adjusted for circuit degradation level."""
        _, race_name, _ = resolve_circuit(circuit_name)
        stats = None
        basis_scope = "global"

        if race_name and TireAgent._circuit_stats:
            candidate = TireAgent._circuit_stats.get((race_name, compound_lower))
            if candidate and candidate["count"] >= 5:
                stats = candidate
                basis_scope = f"{race_name}"

        if stats is None and TireAgent._global_stats:
            stats = TireAgent._global_stats.get(compound_lower)

        if stats:
            if compound_lower == "soft":
                baseline = stats["median"]
            else:
                baseline = (stats["median"] + stats["p75"]) / 2.0
            basis = (
                f"{basis_scope} historical {compound_lower.upper()} stints "
                f"(N={stats['count']}, median={stats['median']:.1f}, p75={stats['p75']:.1f}, max={stats['max']})"
            )
        else:
            baseline = float(DEFAULT_CLIFF_LAPS.get(compound_lower, 20))
            basis = f"playbook baseline for {compound_lower.upper()} compound"

        deg_level = (circuit_metadata or {}).get("degradation_level", "").lower()
        if deg_level == "high":
            dropoff = max(3, int(round(baseline * 0.85)))
            basis += "; adjusted -15% for High circuit degradation"
        elif deg_level == "low":
            dropoff = int(round(baseline * 1.15))
            basis += "; adjusted +15% for Low circuit degradation"
        else:
            dropoff = max(3, int(round(baseline)))

        return dropoff, basis

    def _get_circuit_deg_and_switch_delta(
        self,
        compound_lower: str,
        circuit_name: Optional[str],
    ) -> Tuple[float, float, str]:
        """
        Returns (deg_s_per_lap, compound_switch_gain, metric_note) from FastF1 circuit metrics
        when available, falling back to tire_mechanics playbook baselines.
        """
        circuit_key, _, _ = resolve_circuit(circuit_name)
        cm = (TireAgent._circuit_metrics or {}).get(circuit_key or "", {})
        comp_metrics = cm.get("compounds", {}).get(compound_lower, {})
        measured_slope = comp_metrics.get("median_deg_s_per_lap")

        if measured_slope is not None and comp_metrics.get("deg_slope_samples", 0) >= 5:
            # Clamp slightly negative track-evolution artifacts to a low physical wear floor
            deg_rate = max(0.02, float(measured_slope))
            deg_note = f"FastF1 deg={measured_slope:+.3f} s/lap (N={comp_metrics['deg_slope_samples']})"
        else:
            deg_rate = DEFAULT_LINEAR_WEAR_PER_LAP
            deg_note = f"playbook deg={deg_rate:.2f} s/lap"

        deltas = cm.get("compound_pace_deltas", {})
        switch_gain = COMPOUND_SWITCH_GAIN.get(compound_lower, -0.8)
        if compound_lower == "hard" and deltas.get("medium_vs_hard", {}).get("samples", 0) >= 5:
            measured_delta = deltas["medium_vs_hard"]["median_delta_sec"]
            if measured_delta < 0:
                switch_gain = float(measured_delta)
        elif compound_lower == "medium" and deltas.get("soft_vs_medium", {}).get("samples", 0) >= 5:
            measured_delta = deltas["soft_vs_medium"]["median_delta_sec"]
            if measured_delta < 0:
                switch_gain = float(measured_delta)

        return deg_rate, switch_gain, deg_note

    def run(
        self,
        current_compound: Optional[str],
        current_life: Optional[int],
        circuit_metadata: Optional[dict] = None,
        circuit_name: Optional[str] = None,
    ) -> TireAnalysisOutput:
        missing_telemetry = []
        if not current_compound:
            missing_telemetry.append("current_compound")
        if current_life is None:
            missing_telemetry.append("current_life")

        missing_telemetry.extend(["live_lap_times", "track_temperature", "fuel_load"])

        if not current_compound or current_life is None:
            return TireAnalysisOutput(
                current_compound=current_compound,
                current_life=current_life,
                estimated_dropoff_lap=None,
                pace_status="unknown",
                pace_delta_to_next_compound=None,
                pace_delta_is_estimated=False,
                data_basis="Insufficient tire inputs to evaluate stint state.",
                missing_telemetry=missing_telemetry,
            )

        comp_lower = current_compound.strip().lower()
        _ = self.retriever.get_compound_data(compound=current_compound, circuit_name=circuit_name)

        dropoff_lap, basis = self._compute_dropoff_lap(comp_lower, circuit_name, circuit_metadata)

        if current_life >= dropoff_lap:
            status = "cliff_reached"
        elif current_life >= max(1, dropoff_lap - 3):
            status = "cliff_approaching"
        elif current_life >= max(1, dropoff_lap // 2):
            status = "degrading"
        else:
            status = "optimal"

        deg_rate, switch_gain, deg_note = self._get_circuit_deg_and_switch_delta(comp_lower, circuit_name)
        wear_loss = min(2.5, current_life * deg_rate)
        cliff_extra = CLIFF_PENALTY_GAIN if status == "cliff_reached" else (-0.8 if status == "cliff_approaching" else 0.0)
        estimated_delta = round(switch_gain - wear_loss + cliff_extra, 2)

        return TireAnalysisOutput(
            current_compound=current_compound,
            current_life=current_life,
            estimated_dropoff_lap=dropoff_lap,
            pace_status=status,
            pace_delta_to_next_compound=estimated_delta,
            pace_delta_is_estimated=True,
            data_basis=f"{basis}; {deg_note} (no live lap-time telemetry)",
            missing_telemetry=missing_telemetry,
        )


if __name__ == "__main__":
    agent = TireAgent()
    result = agent.run(current_compound="Hard", current_life=28, circuit_name="bahrain")
    print(result.model_dump_json(indent=2))
