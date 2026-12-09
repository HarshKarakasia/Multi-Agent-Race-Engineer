from typing import Optional
from src.core.circuit_utils import resolve_circuit
from src.rag.vector_store import VectorStoreManager


class StrategyRetriever:
    """
    Queries the strategy_knowledge ChromaDB collection.
    Retrieves circuit pit-window stats and scenario-matched playbook rules.
    """
    def __init__(self):
        self.vector_store = VectorStoreManager(collection_name="strategy_knowledge")

    def get_stint_patterns(
        self,
        compound: Optional[str] = None,
        stint_length: Optional[int] = None,
        circuit_name: Optional[str] = None,
        track_status: Optional[str] = None,
        query_text: Optional[str] = None,
        n_results: int = 3,
    ) -> str:
        """Retrieves historical pit windows, compound stint stats, and relevant strategy playbooks."""
        sections = []
        circuit_key, _, _ = resolve_circuit(circuit_name)

        # 1. Circuit pit-window summary (deterministic lookup)
        if circuit_key:
            pit_windows = self.vector_store.get_by_filter(
                metadata_filter={"$and": [
                    {"doc_type": "circuit_pit_windows"},
                    {"circuit_key": circuit_key},
                ]},
                limit=2,
            )
            if pit_windows:
                lines = "\n".join(f"- {r['document']}" for r in pit_windows)
                sections.append(f"--- Historical Circuit Pit Windows ---\n{lines}")

            if compound:
                comp_stats = self.vector_store.get_by_filter(
                    metadata_filter={"$and": [
                        {"doc_type": "circuit_compound_strategy"},
                        {"circuit_key": circuit_key},
                        {"compound": compound.lower()},
                    ]},
                    limit=2,
                )
                if comp_stats:
                    lines = "\n".join(f"- {r['document']}" for r in comp_stats)
                    sections.append(f"--- Circuit {compound.upper()} Stint Patterns ---\n{lines}")

        # 2. Scenario-aware playbook retrieval
        q_lower = (query_text or "").lower()
        status_lower = (track_status or "").lower()

        if status_lower in ("safety_car", "vsc") or any(k in q_lower for k in ("safety car", "vsc", "sc")):
            semantic_query = "Safety Car Virtual Safety Car pit stop time loss window cheap pit stop"
        elif any(k in q_lower for k in ("rain", "wet", "inter", "damp", "drizzle")) or (compound or "").lower() in ("intermediate", "wet"):
            semantic_query = "Wet weather rain crossover point intermediate full wet dry tires"
        else:
            semantic_query = (
                f"Undercut overcut pit stop delta track position clean air "
                f"{compound or ''} stint {stint_length or ''} {query_text or ''}"
            ).strip()

        playbook_results = self.vector_store.query(
            query_text=semantic_query,
            n_results=n_results,
            metadata_filter={"doc_type": "playbook"},
        )
        if playbook_results:
            lines = "\n".join(f"- {r['document']}" for r in playbook_results)
            sections.append(f"--- Strategy Playbook Guidelines ---\n{lines}")

        if not sections:
            return "No historical strategy data or playbook rules found for this scenario."
        return "\n\n".join(sections)
