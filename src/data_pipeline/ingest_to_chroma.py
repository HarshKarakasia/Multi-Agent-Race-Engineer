"""
ChromaDB Ingestion Script
--------------------------
Reads data/historical/stints.csv and ingests it into two isolated
ChromaDB collections:
  - tire_knowledge  : per-compound stint patterns for the Tire Agent
  - strategy_knowledge : stint-level tactical patterns for the Strategy Agent

Run from the project root:
    python -m src.data_pipeline.ingest_to_chroma
"""
import os
import pandas as pd
import chromadb
from chromadb.config import Settings as ChromaSettings

# Path constants
CSV_PATH = "data/historical/stints.csv"
CHROMA_PATH = "data/vector_db"


def build_tire_document(row: pd.Series) -> str:
    """Converts a stint row into a natural-language tire document."""
    stint_length = row["EndLap"] - row["StartLap"] + 1
    return (
        f"In the {row['Year']} {row['Race']}, driver {row['Driver']} ran a "
        f"{row['Compound']} stint from lap {int(row['StartLap'])} to lap {int(row['EndLap'])} "
        f"({int(stint_length)} laps)."
    )


def build_strategy_document(row: pd.Series) -> str:
    """Converts a stint row into a natural-language strategy document."""
    stint_length = row["EndLap"] - row["StartLap"] + 1
    return (
        f"Strategy record: {row['Year']} {row['Race']} — Driver {row['Driver']} "
        f"started stint {int(row['Stint'])} on {row['Compound']} tyres at lap {int(row['StartLap'])} "
        f"and finished at lap {int(row['EndLap'])} ({int(stint_length)} laps on this compound)."
    )


def ingest(csv_path: str = CSV_PATH, chroma_path: str = CHROMA_PATH):
    print(f"[Ingestion] Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)

    # Drop rows with unknown compounds (NaN or 'None')
    df = df[df["Compound"].notna() & (df["Compound"] != "None")].copy()
    print(f"[Ingestion] {len(df)} valid stints loaded after filtering.")

    # Init persistent ChromaDB client
    os.makedirs(chroma_path, exist_ok=True)
    client = chromadb.PersistentClient(path=chroma_path)

    # --- Collection 1: Tire Knowledge ---
    print("[Ingestion] Setting up 'tire_knowledge' collection...")
    tire_col = client.get_or_create_collection(
        name="tire_knowledge",
        metadata={"hnsw:space": "cosine"}
    )

    tire_docs, tire_ids, tire_metas = [], [], []
    for idx, row in df.iterrows():
        tire_docs.append(build_tire_document(row))
        tire_ids.append(f"tire_{idx}")
        tire_metas.append({
            "compound": row["Compound"].lower(),
            "year": int(row["Year"]),
            "race": row["Race"],
            "driver": row["Driver"],
            "stint_length": int(row["EndLap"] - row["StartLap"] + 1),
        })

    # Batch upsert in chunks of 500 to avoid memory issues
    batch_size = 500
    for i in range(0, len(tire_docs), batch_size):
        tire_col.upsert(
            documents=tire_docs[i:i+batch_size],
            ids=tire_ids[i:i+batch_size],
            metadatas=tire_metas[i:i+batch_size],
        )
        print(f"  [tire_knowledge] Upserted batch {i//batch_size + 1} ({min(i+batch_size, len(tire_docs))}/{len(tire_docs)})")

    # --- Collection 2: Strategy Knowledge ---
    print("[Ingestion] Setting up 'strategy_knowledge' collection...")
    strat_col = client.get_or_create_collection(
        name="strategy_knowledge",
        metadata={"hnsw:space": "cosine"}
    )

    strat_docs, strat_ids, strat_metas = [], [], []
    for idx, row in df.iterrows():
        strat_docs.append(build_strategy_document(row))
        strat_ids.append(f"strat_{idx}")
        strat_metas.append({
            "year": int(row["Year"]),
            "race": row["Race"],
            "driver": row["Driver"],
            "compound": row["Compound"].lower(),
            "stint_number": int(row["Stint"]),
            "stint_length": int(row["EndLap"] - row["StartLap"] + 1),
            "topic": "stint_strategy",
        })

    for i in range(0, len(strat_docs), batch_size):
        strat_col.upsert(
            documents=strat_docs[i:i+batch_size],
            ids=strat_ids[i:i+batch_size],
            metadatas=strat_metas[i:i+batch_size],
        )
        print(f"  [strategy_knowledge] Upserted batch {i//batch_size + 1} ({min(i+batch_size, len(strat_docs))}/{len(strat_docs)})")

    print(f"\n[Ingestion] Done! Tire docs: {tire_col.count()} | Strategy docs: {strat_col.count()}")


if __name__ == "__main__":
    ingest()
