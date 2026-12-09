"""
ChromaDB Ingestion Script
--------------------------
Rebuilds the two isolated ChromaDB collections from:
  1. data/historical/stints.csv  -> aggregated per-compound and per-circuit stint statistics
                                    and historical pit-stop windows (filtering <3 lap outliers)
  2. data/playbooks/*.md         -> domain strategy & tire mechanics playbooks chunked by section

Run from the project root:
    python -m src.data_pipeline.ingest_to_chroma
"""
import glob
import json
import os
import re
import pandas as pd
import chromadb

from src.core.circuit_utils import RACE_TO_KEY

CSV_PATH = "data/historical/stints.csv"
METRICS_PATH = "data/historical/circuit_compound_metrics.json"
PLAYBOOKS_DIR = "data/playbooks"
CHROMA_PATH = "data/vector_db"
MIN_REPRESENTATIVE_STINT_LAPS = 3


def chunk_markdown_playbook(filepath: str) -> list[dict]:
    """Splits a markdown playbook into section-level chunks preserving document context."""
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read().strip()

    filename = os.path.basename(filepath)
    lines = text.splitlines()
    title = filename
    for line in lines:
        if line.startswith("# "):
            title = line[2:].strip()
            break

    # Split on level-2 headings (## ...)
    sections = re.split(r"(?m)^##\s+", text)
    chunks = []
    for idx, section in enumerate(sections):
        section = section.strip()
        if not section or (idx == 0 and section.startswith("# ") and "\n" not in section):
            continue
        if idx == 0 and section.startswith("# "):
            # Preamble if any
            heading = "Overview"
            body = section
        else:
            first_nl = section.find("\n")
            if first_nl == -1:
                heading = section
                body = ""
            else:
                heading = section[:first_nl].strip()
                body = section[first_nl + 1 :].strip()

        if not body:
            continue

        chunk_text = f"[{title} — {heading}]\n{body}"
        chunks.append({
            "id": f"playbook_{os.path.splitext(filename)[0]}_{idx}",
            "document": chunk_text,
            "metadata": {
                "doc_type": "playbook",
                "playbook": filename,
                "section": heading,
                "compound": _infer_playbook_compound(filename, heading, body),
            },
        })
    return chunks


def _infer_playbook_compound(filename: str, heading: str, body: str) -> str:
    """Tags playbook chunks for filtering while keeping general sections tagged 'all'."""
    combined = f"{heading} {body}".lower()
    if "soft" in heading.lower():
        return "soft"
    if "medium" in heading.lower():
        return "medium"
    if "hard" in heading.lower():
        return "hard"
    if "rain" in filename.lower() or "wet" in heading.lower() or "inter" in heading.lower():
        return "wet"
    return "all"


def build_aggregated_stats(csv_path: str = CSV_PATH, metrics_path: str = METRICS_PATH) -> tuple[list[dict], list[dict]]:
    """
    Aggregates raw stints into statistical tire and strategy summaries,
    enriched with FastF1 measured degradation slopes, pace deltas, and pit-lane losses.
    Returns (tire_stat_records, strategy_stat_records).
    """
    df = pd.read_csv(csv_path)
    df = df[df["Compound"].notna() & (df["Compound"] != "None")].copy()
    df["StintLength"] = df["EndLap"] - df["StartLap"] + 1
    df["CompoundLower"] = df["Compound"].str.lower()

    circuit_metrics = {}
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            circuit_metrics = json.load(f)

    # Representative dry/wet stints (>= 3 laps removes lap-1 crashes, red-flag restarts, etc.)
    rep = df[df["StintLength"] >= MIN_REPRESENTATIVE_STINT_LAPS].copy()
    race_laps = df.groupby("Race")["EndLap"].max().astype(int).to_dict()

    tire_records: list[dict] = []
    strategy_records: list[dict] = []

    # 1. Global per-compound stint statistics
    for comp, grp in rep.groupby("CompoundLower"):
        lengths = grp["StintLength"]
        p25 = int(round(lengths.quantile(0.25)))
        med = int(round(lengths.median()))
        p75 = int(round(lengths.quantile(0.75)))
        max_len = int(lengths.max())
        min_len = int(lengths.min())
        n = int(len(lengths))

        doc = (
            f"Global {comp.upper()} tyre stint statistics (2022-2023 across all circuits, "
            f"N={n} representative stints >=3 laps): typical range (p25-p75) is {p25}-{p75} laps, "
            f"median stint length {med} laps, min {min_len} laps, max {max_len} laps."
        )
        tire_records.append({
            "id": f"tire_global_{comp}",
            "document": doc,
            "metadata": {
                "doc_type": "global_compound_stats",
                "compound": comp,
                "circuit_key": "all",
                "race": "all",
                "sample_count": n,
                "median_laps": med,
                "p25_laps": p25,
                "p75_laps": p75,
                "max_laps": max_len,
            },
        })

    # 2. Per-circuit + per-compound stint statistics (with FastF1 degradation slopes)
    for (race, comp), grp in rep.groupby(["Race", "CompoundLower"]):
        lengths = grp["StintLength"]
        p25 = int(round(lengths.quantile(0.25)))
        med = int(round(lengths.median()))
        p75 = int(round(lengths.quantile(0.75)))
        max_len = int(lengths.max())
        min_len = int(lengths.min())
        n = int(len(lengths))
        circuit_key = RACE_TO_KEY.get(race, race.lower())
        total_laps = race_laps.get(race, 0)

        cm = circuit_metrics.get(circuit_key, {})
        comp_m = cm.get("compounds", {}).get(comp, {})
        deg_slope = comp_m.get("median_deg_s_per_lap")
        deg_text = (
            f" Measured fuel-corrected degradation slope: {deg_slope:+.3f} s/lap "
            f"(N={comp_m.get('deg_slope_samples', 0)} clean stints)."
            if deg_slope is not None
            else ""
        )

        tire_doc = (
            f"Circuit {race} ({circuit_key}, {total_laps} laps) — Historical {comp.upper()} tyre stint "
            f"statistics (2022-2023, N={n} stints >=3 laps): typical range (p25-p75) {p25}-{p75} laps, "
            f"median {med} laps, min {min_len} laps, max {max_len} laps.{deg_text}"
        )
        tire_records.append({
            "id": f"tire_circuit_{circuit_key}_{comp}",
            "document": tire_doc,
            "metadata": {
                "doc_type": "circuit_compound_stats",
                "compound": comp,
                "circuit_key": circuit_key,
                "race": race,
                "sample_count": n,
                "median_laps": med,
                "p25_laps": p25,
                "p75_laps": p75,
                "max_laps": max_len,
            },
        })

        strat_doc = (
            f"Historical stint pattern at {race} ({circuit_key}, {total_laps} laps) on {comp.upper()} tyres: "
            f"drivers typically ran {p25}-{p75} laps (median {med} laps, max {max_len} laps across N={n} stints).{deg_text}"
        )
        strategy_records.append({
            "id": f"strat_circuit_{circuit_key}_{comp}",
            "document": strat_doc,
            "metadata": {
                "doc_type": "circuit_compound_strategy",
                "compound": comp,
                "circuit_key": circuit_key,
                "race": race,
                "sample_count": n,
                "median_laps": med,
            },
        })

    # 3. Per-circuit pit stop windows + FastF1 measured pit loss & compound pace deltas
    max_stint = df.groupby(["Year", "Race", "Driver"])["Stint"].transform("max")
    pit_stints = df[(df["Stint"] < max_stint) & (df["StintLength"] >= MIN_REPRESENTATIVE_STINT_LAPS)].copy()

    for race, r_grp in pit_stints.groupby("Race"):
        circuit_key = RACE_TO_KEY.get(race, race.lower())
        total_laps = race_laps.get(race, 0)
        window_parts = []
        for stint_num in sorted(r_grp["Stint"].unique()):
            if stint_num > 3:
                continue
            s_grp = r_grp[r_grp["Stint"] == stint_num]
            if len(s_grp) < 3:
                continue
            end_laps = s_grp["EndLap"]
            w_p25 = int(round(end_laps.quantile(0.25)))
            w_med = int(round(end_laps.median()))
            w_p75 = int(round(end_laps.quantile(0.75)))
            window_parts.append(
                f"Stint {int(stint_num)} pit window median lap {w_med} (p25-p75: laps {w_p25}-{w_p75}, N={len(s_grp)})"
            )

        comp_counts = rep[rep["Race"] == race]["CompoundLower"].value_counts().to_dict()
        comp_summary = ", ".join(f"{c.upper()} ({cnt})" for c, cnt in comp_counts.items())

        cm = circuit_metrics.get(circuit_key, {})
        pit_loss_str = (
            f" Measured green-flag pit lane loss: {cm['pit_lane_time_loss_sec']}s "
            f"(N={cm.get('pit_loss_samples', 0)} stops)."
            if cm.get("pit_lane_time_loss_sec") is not None
            else ""
        )
        deltas = cm.get("compound_pace_deltas", {})
        delta_parts = [
            f"{pair.replace('_', ' ')}: {info['median_delta_sec']:+.2f}s (N={info['samples']})"
            for pair, info in deltas.items()
        ]
        delta_str = f" Measured pace deltas: {', '.join(delta_parts)}." if delta_parts else ""

        if window_parts:
            doc = (
                f"Pit window summary for {race} ({circuit_key}, {total_laps} laps): "
                + "; ".join(window_parts)
                + f". Representative compound usage: {comp_summary}.{pit_loss_str}{delta_str}"
            )
            strategy_records.append({
                "id": f"strat_pitwindow_{circuit_key}",
                "document": doc,
                "metadata": {
                    "doc_type": "circuit_pit_windows",
                    "compound": "all",
                    "circuit_key": circuit_key,
                    "race": race,
                },
            })

    return tire_records, strategy_records


def _recreate_collection(client: chromadb.PersistentClient, name: str):
    """Deletes any existing stale collection and creates a fresh cosine collection."""
    try:
        client.delete_collection(name=name)
    except Exception:
        pass
    return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"})


def ingest(
    csv_path: str = CSV_PATH,
    playbooks_dir: str = PLAYBOOKS_DIR,
    chroma_path: str = CHROMA_PATH,
):
    print(f"[Ingestion] Aggregating stint statistics from {csv_path}...")
    tire_stats, strat_stats = build_aggregated_stats(csv_path)

    print(f"[Ingestion] Chunking playbooks from {playbooks_dir}...")
    playbook_files = sorted(glob.glob(os.path.join(playbooks_dir, "*.md")))
    tire_playbooks = []
    strategy_playbooks = []
    for path in playbook_files:
        chunks = chunk_markdown_playbook(path)
        strategy_playbooks.extend(chunks)
        if os.path.basename(path) == "tire_mechanics.md":
            tire_playbooks.extend(chunks)

    os.makedirs(chroma_path, exist_ok=True)
    client = chromadb.PersistentClient(path=chroma_path)

    # Rebuild tire_knowledge
    tire_col = _recreate_collection(client, "tire_knowledge")
    all_tire = tire_stats + tire_playbooks
    tire_col.upsert(
        documents=[r["document"] for r in all_tire],
        ids=[r["id"] for r in all_tire],
        metadatas=[r["metadata"] for r in all_tire],
    )
    print(f"  [tire_knowledge] Loaded {len(tire_stats)} stat summaries + {len(tire_playbooks)} playbook chunks ({tire_col.count()} total).")

    # Rebuild strategy_knowledge
    strat_col = _recreate_collection(client, "strategy_knowledge")
    all_strat = strat_stats + strategy_playbooks
    strat_col.upsert(
        documents=[r["document"] for r in all_strat],
        ids=[r["id"] for r in all_strat],
        metadatas=[r["metadata"] for r in all_strat],
    )
    print(f"  [strategy_knowledge] Loaded {len(strat_stats)} stat summaries + {len(strategy_playbooks)} playbook chunks ({strat_col.count()} total).")


if __name__ == "__main__":
    ingest()
