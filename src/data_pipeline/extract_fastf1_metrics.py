"""
Offline FastF1 Metric Extractor
------------------------------
Reads all cached 2022 and 2023 race sessions from data/cache/ (offline mode)
and computes real empirical metrics across all 24 circuits:
  1. Per-circuit green-flag pit-lane time loss (seconds)
  2. Per-circuit, per-compound fuel-corrected degradation slope (s/lap)
  3. Per-circuit within-driver compound pace deltas (e.g., SOFT vs MEDIUM, MEDIUM vs HARD)
  4. Per-circuit, per-compound stint length quantiles (p25, median, p75, max)
  5. Expands data/circuits_db.json to all 24 circuits and saves
     data/historical/circuit_compound_metrics.json

Run from the project root:
    python -m src.data_pipeline.extract_fastf1_metrics
"""
import glob
import json
import os
import re
from collections import defaultdict
from typing import Dict, List, Tuple

import fastf1
import numpy as np
import pandas as pd

from src.core.circuit_utils import RACE_TO_KEY

CACHE_DIR = "data/cache"
CIRCUITS_DB_PATH = "data/circuits_db.json"
METRICS_OUT_PATH = "data/historical/circuit_compound_metrics.json"
FUEL_EFFECT_SEC_PER_LAP = 0.055  # ~0.33s per 10kg fuel, ~1.65 kg/lap

# Domain metadata for all 24 circuits in 2022-2023 (pit_lane_time_loss and degradation_level
# will be updated/calibrated using measured FastF1 metrics while preserving expert traits)
BASE_CIRCUIT_PROFILES: Dict[str, dict] = {
    "bahrain": {
        "display_name": "Bahrain Grand Prix",
        "track_type": "Permanent",
        "overtaking_difficulty": "Low",
        "typical_strategy": "2-Stop",
        "tactical_bias": "Undercut is very powerful; prioritize fresh rubber over track position.",
    },
    "jeddah": {
        "display_name": "Saudi Arabian Grand Prix",
        "track_type": "Street, High-Speed",
        "overtaking_difficulty": "Medium",
        "typical_strategy": "1-Stop (Safety Car sensitive)",
        "tactical_bias": "High wall-proximity Safety Car probability; track position matters on Medium-Hard 1-stop.",
    },
    "melbourne": {
        "display_name": "Australian Grand Prix",
        "track_type": "Street / Parkland",
        "overtaking_difficulty": "Medium",
        "typical_strategy": "1-Stop or 2-Stop",
        "tactical_bias": "High Safety Car / VSC probability; moderate undercut gain with DRS zones.",
    },
    "imola": {
        "display_name": "Emilia Romagna Grand Prix",
        "track_type": "Permanent, Narrow",
        "overtaking_difficulty": "High",
        "typical_strategy": "1-Stop",
        "tactical_bias": "Track position is critical due to narrow track and long pit loss; favor overcut or 1-stop.",
    },
    "miami": {
        "display_name": "Miami Grand Prix",
        "track_type": "Street, Temporary",
        "overtaking_difficulty": "Medium",
        "typical_strategy": "1-Stop",
        "tactical_bias": "Long DRS straights allow passing; thermal degradation and Safety Cars drive strategy.",
    },
    "barcelona": {
        "display_name": "Spanish Grand Prix",
        "track_type": "Permanent",
        "overtaking_difficulty": "Medium",
        "typical_strategy": "2-Stop",
        "tactical_bias": "High front-left wear makes undercut effective; multi-stop fresh-tire pace usually wins.",
    },
    "monaco": {
        "display_name": "Monaco Grand Prix",
        "track_type": "Street",
        "overtaking_difficulty": "Very High",
        "typical_strategy": "1-Stop",
        "tactical_bias": "Track position is king; overcut preferred to avoid entering traffic.",
    },
    "baku": {
        "display_name": "Azerbaijan Grand Prix",
        "track_type": "Street",
        "overtaking_difficulty": "Low",
        "typical_strategy": "1-Stop (Safety Car dependent)",
        "tactical_bias": "Massive slipstream allows on-track passing; stay alert for sudden Safety Car pit windows.",
    },
    "montreal": {
        "display_name": "Canadian Grand Prix",
        "track_type": "Semi-Permanent",
        "overtaking_difficulty": "Low",
        "typical_strategy": "1-Stop or 2-Stop",
        "tactical_bias": "Low pit loss and Wall of Champions Safety Car risk make opportunistic pit stops rewarding.",
    },
    "silverstone": {
        "display_name": "British Grand Prix",
        "track_type": "Permanent, High-Speed",
        "overtaking_difficulty": "Medium",
        "typical_strategy": "2-Stop",
        "tactical_bias": "High lateral loads stress front-left tire; undercut is effective and passing is possible.",
    },
    "spielberg": {
        "display_name": "Austrian Grand Prix",
        "track_type": "Permanent, Short Lap",
        "overtaking_difficulty": "Low",
        "typical_strategy": "2-Stop",
        "tactical_bias": "Three DRS zones make overtaking easy; short lap amplifies undercut and tire-delta gains.",
    },
    "paul ricard": {
        "display_name": "French Grand Prix",
        "track_type": "Permanent",
        "overtaking_difficulty": "Medium",
        "typical_strategy": "1-Stop or 2-Stop",
        "tactical_bias": "High track temperatures stress front tires; Mistral straight enables DRS overtakes.",
    },
    "hungaroring": {
        "display_name": "Hungarian Grand Prix",
        "track_type": "Permanent, Twisty",
        "overtaking_difficulty": "High",
        "typical_strategy": "2-Stop",
        "tactical_bias": "Hard to pass on track despite high wear; aggressive undercut is often required for track position.",
    },
    "spa": {
        "display_name": "Belgian Grand Prix",
        "track_type": "Permanent, High-Speed",
        "overtaking_difficulty": "Low",
        "typical_strategy": "2-Stop",
        "tactical_bias": "Kemmel straight makes overtaking easy; prioritize fresh-tire pace over holding track position.",
    },
    "zandvoort": {
        "display_name": "Dutch Grand Prix",
        "track_type": "Permanent, Narrow",
        "overtaking_difficulty": "High",
        "typical_strategy": "2-Stop",
        "tactical_bias": "Narrow circuit makes passing tough; pit timing must avoid dropping into midfield traffic.",
    },
    "monza": {
        "display_name": "Italian Grand Prix",
        "track_type": "Permanent, High-Speed",
        "overtaking_difficulty": "Medium",
        "typical_strategy": "1-Stop",
        "tactical_bias": "Slipstream effect is massive; undercut is weak due to low degradation and long pit loss.",
    },
    "singapore": {
        "display_name": "Singapore Grand Prix",
        "track_type": "Street",
        "overtaking_difficulty": "High",
        "typical_strategy": "1-Stop or 2-Stop (Safety Car dependent)",
        "tactical_bias": "High safety car probability; pit loss is massive, so track position is critical unless tire delta exceeds 2 seconds.",
    },
    "suzuka": {
        "display_name": "Japanese Grand Prix",
        "track_type": "Permanent, High-Speed",
        "overtaking_difficulty": "Medium",
        "typical_strategy": "2-Stop",
        "tactical_bias": "High-energy corners cause severe tire wear; powerful undercut outweighs minor track position loss.",
    },
    "lusail": {
        "display_name": "Qatar Grand Prix",
        "track_type": "Permanent, High-Speed",
        "overtaking_difficulty": "Medium",
        "typical_strategy": "2-Stop or 3-Stop",
        "tactical_bias": "Extreme lateral loads create heavy tire degradation; fresh rubber dominates strategy.",
    },
    "cota": {
        "display_name": "United States Grand Prix",
        "track_type": "Permanent",
        "overtaking_difficulty": "Low",
        "typical_strategy": "2-Stop",
        "tactical_bias": "Bumpy abrasive surface drives high wear; undercut is strong and passing into Turn 1/12 is viable.",
    },
    "mexico city": {
        "display_name": "Mexico City Grand Prix",
        "track_type": "Permanent, High-Altitude",
        "overtaking_difficulty": "Medium",
        "typical_strategy": "1-Stop",
        "tactical_bias": "Low air density reduces downforce and cooling; track position and brake/engine temps matter.",
    },
    "interlagos": {
        "display_name": "São Paulo Grand Prix",
        "track_type": "Permanent",
        "overtaking_difficulty": "Low",
        "typical_strategy": "2-Stop",
        "tactical_bias": "Easy DRS overtaking into Turn 1/4 favors aggressive 2-stop tire pace and undercut/offset calls.",
    },
    "las vegas": {
        "display_name": "Las Vegas Grand Prix",
        "track_type": "Street, High-Speed",
        "overtaking_difficulty": "Low",
        "typical_strategy": "1-Stop or 2-Stop",
        "tactical_bias": "Long Strip straight enables easy overtaking; cool track temps slow tire warm-up on Hard out-laps.",
    },
    "yas marina": {
        "display_name": "Abu Dhabi Grand Prix",
        "track_type": "Permanent",
        "overtaking_difficulty": "Medium",
        "typical_strategy": "1-Stop or 2-Stop",
        "tactical_bias": "Rear-limited traction zones create moderate-high wear; undercut is effective in the middle stint.",
    },
}


def discover_cached_sessions(cache_dir: str = CACHE_DIR) -> List[Tuple[int, str]]:
    """Finds all (year, race_name) pairs present in the local FastF1 cache."""
    sessions = []
    for path in sorted(glob.glob(os.path.join(cache_dir, "202*", "*", "*_Race"))):
        parts = os.path.normpath(path).split(os.sep)
        year = int(parts[-3])
        event_folder = parts[-2]
        # Strip leading YYYY-MM-DD_ and replace underscores with spaces
        race_name = re.sub(r"^\d{4}-\d{2}-\d{2}_", "", event_folder).replace("_", " ")
        # Restore São Paulo accent if folder had Sao_Paulo
        if race_name == "Sao Paulo Grand Prix":
            race_name = "São Paulo Grand Prix"
        sessions.append((year, race_name))
    return sessions


def compute_session_metrics(year: int, race_name: str) -> dict:
    """Extracts pit loss, per-stint degradation slopes, and compound pace deltas for one race."""
    session = fastf1.get_session(year, race_name, "R")
    session.load(telemetry=False, weather=False, messages=False)
    laps = session.laps.copy()
    if laps.empty:
        return {}

    laps["LapTimeSec"] = laps["LapTime"].dt.total_seconds()
    total_laps = int(laps["LapNumber"].max())

    # 1. Green-flag pit-stop time loss
    pit_losses = []
    for _, drv_laps in laps.groupby("Driver"):
        drv_laps = drv_laps.sort_values("LapNumber").reset_index(drop=True)
        in_indices = drv_laps.index[drv_laps["PitInTime"].notna()].tolist()
        for idx in in_indices:
            if idx + 1 >= len(drv_laps):
                continue
            in_row = drv_laps.iloc[idx]
            out_row = drv_laps.iloc[idx + 1]
            if pd.isna(out_row["PitOutTime"]):
                continue
            if str(in_row.get("TrackStatus")) != "1" or str(out_row.get("TrackStatus")) != "1":
                continue
            if pd.isna(in_row["LapTimeSec"]) or pd.isna(out_row["LapTimeSec"]):
                continue

            # Surrounding clean green flying laps for the same driver
            around = drv_laps[
                (drv_laps["LapNumber"].between(in_row["LapNumber"] - 4, out_row["LapNumber"] + 4))
                & (drv_laps["IsAccurate"] == True)
                & (drv_laps["TrackStatus"].astype(str) == "1")
                & (drv_laps["PitInTime"].isna())
                & (drv_laps["PitOutTime"].isna())
                & (drv_laps["LapTimeSec"].notna())
            ]["LapTimeSec"]
            if len(around) < 3:
                continue

            baseline = float(around.median())
            loss = float(in_row["LapTimeSec"] + out_row["LapTimeSec"] - 2.0 * baseline)
            if 12.0 <= loss <= 40.0:
                pit_losses.append(loss)

    # 2. Clean green-flag laps for degradation & compound pace
    clean = laps[
        (laps["IsAccurate"] == True)
        & (laps["TrackStatus"].astype(str) == "1")
        & (laps["PitInTime"].isna())
        & (laps["PitOutTime"].isna())
        & (laps["LapTimeSec"].notna())
        & (laps["Compound"].notna())
        & (laps["Compound"] != "None")
        & (laps["TyreLife"].notna())
    ].copy()
    if "Deleted" in clean.columns:
        clean = clean[clean["Deleted"] != True].copy()

    if clean.empty:
        return {"total_laps": total_laps, "pit_losses": pit_losses, "slopes": [], "pace_deltas": []}

    fastest = clean["LapTimeSec"].min()
    clean = clean[clean["LapTimeSec"] <= fastest * 1.07].copy()
    # Fuel-correct lap times to zero-fuel baseline
    clean["ZeroFuelSec"] = clean["LapTimeSec"] - (total_laps - clean["LapNumber"]) * FUEL_EFFECT_SEC_PER_LAP
    clean["CompLower"] = clean["Compound"].str.lower()

    # Within-stint degradation slopes (s/lap)
    slopes = []
    for (drv, stint, comp), grp in clean.groupby(["Driver", "Stint", "CompLower"]):
        if len(grp) < 5:
            continue
        # Drop single-lap traffic/outlier spikes >2.5s above stint median
        med_zf = grp["ZeroFuelSec"].median()
        grp_clean = grp[grp["ZeroFuelSec"] <= med_zf + 2.5]
        if len(grp_clean) < 5 or grp_clean["TyreLife"].nunique() < 4:
            continue
        slope = float(np.polyfit(grp_clean["TyreLife"].values, grp_clean["ZeroFuelSec"].values, 1)[0])
        if -0.10 <= slope <= 0.50:
            slopes.append((comp, slope))

    # Within-driver compound pace deltas (only dry compounds: soft, medium, hard)
    dry = clean[clean["CompLower"].isin(["soft", "medium", "hard"])].copy()
    pace_deltas = []  # (pair_key, delta_sec) where delta < 0 means first compound is faster
    for drv, d_grp in dry.groupby("Driver"):
        comp_paces = {}
        for comp, c_grp in d_grp.groupby("CompLower"):
            # Use early-to-mid stint laps (TyreLife <= 12) where possible for fair fresh-tire comparison
            early = c_grp[c_grp["TyreLife"] <= 12]
            sample = early if len(early) >= 3 else c_grp
            if len(sample) >= 3:
                comp_paces[comp] = float(sample["ZeroFuelSec"].median())
        if "soft" in comp_paces and "medium" in comp_paces:
            delta = comp_paces["soft"] - comp_paces["medium"]
            if -2.5 <= delta <= 1.0:
                pace_deltas.append(("soft_vs_medium", delta))
        if "medium" in comp_paces and "hard" in comp_paces:
            delta = comp_paces["medium"] - comp_paces["hard"]
            if -2.5 <= delta <= 1.0:
                pace_deltas.append(("medium_vs_hard", delta))
        if "soft" in comp_paces and "hard" in comp_paces:
            delta = comp_paces["soft"] - comp_paces["hard"]
            if -3.5 <= delta <= 1.0:
                pace_deltas.append(("soft_vs_hard", delta))

    return {
        "total_laps": total_laps,
        "pit_losses": pit_losses,
        "slopes": slopes,
        "pace_deltas": pace_deltas,
    }


def classify_degradation_level(dry_slopes: List[float]) -> str:
    """Classifies circuit degradation level from median fuel-corrected slope (s/lap)."""
    if not dry_slopes:
        return "Medium"
    med = float(np.median(dry_slopes))
    if med >= 0.085:
        return "High"
    if med <= 0.05:
        return "Low"
    return "Medium"


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    fastf1.Cache.enable_cache(CACHE_DIR)
    fastf1.Cache.offline_mode(True)

    sessions = discover_cached_sessions(CACHE_DIR)
    print(f"[FastF1 Metrics] Found {len(sessions)} cached race sessions.")

    agg_by_race = defaultdict(lambda: {"total_laps": [], "pit_losses": [], "slopes": defaultdict(list), "pace_deltas": defaultdict(list)})

    for year, race_name in sessions:
        print(f"  Processing {year} {race_name}...")
        try:
            m = compute_session_metrics(year, race_name)
            if not m:
                continue
            rec = agg_by_race[race_name]
            rec["total_laps"].append(m["total_laps"])
            rec["pit_losses"].extend(m["pit_losses"])
            for comp, s in m["slopes"]:
                rec["slopes"][comp].append(s)
            for pair, d in m["pace_deltas"]:
                rec["pace_deltas"][pair].append(d)
        except Exception as e:
            print(f"  [Warning] Failed {year} {race_name}: {e}")

    # Load existing stints.csv for stint length quantiles
    stints_df = pd.read_csv("data/historical/stints.csv")
    stints_df = stints_df[stints_df["Compound"].notna() & (stints_df["Compound"] != "None")].copy()
    stints_df["Len"] = stints_df["EndLap"] - stints_df["StartLap"] + 1
    stints_df["CompLower"] = stints_df["Compound"].str.lower()
    rep_stints = stints_df[stints_df["Len"] >= 3]

    # Build expanded circuits_db.json and circuit_compound_metrics.json
    circuits_db: Dict[str, dict] = {}
    metrics_out: Dict[str, dict] = {}

    for race_name in sorted(agg_by_race.keys()):
        circuit_key = RACE_TO_KEY.get(race_name, race_name.lower())
        rec = agg_by_race[race_name]
        profile = BASE_CIRCUIT_PROFILES.get(circuit_key, {})

        total_laps = int(max(rec["total_laps"])) if rec["total_laps"] else 55
        pit_loss = round(float(np.median(rec["pit_losses"])), 1) if rec["pit_losses"] else 22.0

        dry_slopes = []
        for c in ("soft", "medium", "hard"):
            dry_slopes.extend(rec["slopes"].get(c, []))
        deg_level = classify_degradation_level(dry_slopes)

        circuits_db[circuit_key] = {
            "display_name": profile.get("display_name", race_name),
            "total_laps": total_laps,
            "track_type": profile.get("track_type", "Permanent"),
            "overtaking_difficulty": profile.get("overtaking_difficulty", "Medium"),
            "degradation_level": deg_level,
            "pit_lane_time_loss": pit_loss,
            "typical_strategy": profile.get("typical_strategy", "1-Stop or 2-Stop"),
            "tactical_bias": profile.get("tactical_bias", "Balance tire life against pit-lane time loss."),
        }

        compound_metrics = {}
        r_stints = rep_stints[rep_stints["Race"] == race_name]
        for comp in sorted(set(list(rec["slopes"].keys()) + r_stints["CompLower"].unique().tolist())):
            comp_slopes = rec["slopes"].get(comp, [])
            c_lens = r_stints[r_stints["CompLower"] == comp]["Len"]
            compound_metrics[comp] = {
                "stint_count": int(len(c_lens)),
                "median_stint_laps": float(round(c_lens.median(), 1)) if len(c_lens) else None,
                "p25_stint_laps": float(round(c_lens.quantile(0.25), 1)) if len(c_lens) else None,
                "p75_stint_laps": float(round(c_lens.quantile(0.75), 1)) if len(c_lens) else None,
                "max_stint_laps": int(c_lens.max()) if len(c_lens) else None,
                "deg_slope_samples": int(len(comp_slopes)),
                "median_deg_s_per_lap": round(float(np.median(comp_slopes)), 3) if comp_slopes else None,
            }

        pace_deltas = {
            pair: {
                "samples": len(vals),
                "median_delta_sec": round(float(np.median(vals)), 2),
            }
            for pair, vals in rec["pace_deltas"].items()
            if vals
        }

        metrics_out[circuit_key] = {
            "race": race_name,
            "total_laps": total_laps,
            "pit_loss_samples": len(rec["pit_losses"]),
            "pit_lane_time_loss_sec": pit_loss,
            "degradation_level": deg_level,
            "compounds": compound_metrics,
            "compound_pace_deltas": pace_deltas,
        }

    with open(CIRCUITS_DB_PATH, "w", encoding="utf-8") as f:
        json.dump(circuits_db, f, indent=2, ensure_ascii=False)
    print(f"[FastF1 Metrics] Wrote {len(circuits_db)} circuits to {CIRCUITS_DB_PATH}.")

    with open(METRICS_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2, ensure_ascii=False)
    print(f"[FastF1 Metrics] Wrote detailed metrics to {METRICS_OUT_PATH}.")


if __name__ == "__main__":
    main()

