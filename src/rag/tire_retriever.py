from typing import Optional
from src.core.circuit_utils import resolve_circuit
from src.rag.vector_store import VectorStoreManager


class TireRetriever:
    """
    Queries the tire_knowledge ChromaDB collection.
    Combines deterministic per-circuit/global stint stats with tire mechanics playbook rules.
    """
    def __init__(self):
        self.vector_store = VectorStoreManager(collection_name="tire_knowledge")

    def get_compound_data(
        self,
        compound: str,
        circuit_name: Optional[str] = None,
        n_results: int = 3,
    ) -> str:
        """Retrieves aggregated historical stats and tire mechanics rules for a compound."""
        comp = compound.lower()
        sections = []

        # 1. Circuit-specific historical stats (deterministic lookup)
        circuit_key, _, _ = resolve_circuit(circuit_name)
        if circuit_key:
            circuit_stats = self.vector_store.get_by_filter(
                metadata_filter={"$and": [
                    {"doc_type": "circuit_compound_stats"},
                    {"circuit_key": circuit_key},
                    {"compound": comp},
                ]},
                limit=2,
            )
            if circuit_stats:
                lines = "\n".join(f"- {r['document']}" for r in circuit_stats)
                sections.append(f"--- Circuit Historical {compound.upper()} Stats ---\n{lines}")

        # 2. Global compound historical stats (deterministic lookup)
        global_stats = self.vector_store.get_by_filter(
            metadata_filter={"$and": [
                {"doc_type": "global_compound_stats"},
                {"compound": comp},
            ]},
            limit=2,
        )
        if global_stats:
            lines = "\n".join(f"- {r['document']}" for r in global_stats)
            sections.append(f"--- Global Historical {compound.upper()} Stats ---\n{lines}")

        # 3. Tire mechanics playbook rules (semantic lookup)
        playbook_results = self.vector_store.query(
            query_text=f"{compound} tyre degradation profile cliff wear pace delta",
            n_results=n_results,
            metadata_filter={"doc_type": "playbook"},
        )
        if playbook_results:
            lines = "\n".join(f"- {r['document']}" for r in playbook_results)
            sections.append(f"--- Tyre Mechanics Playbook ---\n{lines}")

        if not sections:
            return f"No historical or playbook data found for compound: {compound}"
        return "\n\n".join(sections)
