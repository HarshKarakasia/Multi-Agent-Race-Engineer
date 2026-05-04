from src.rag.vector_store import VectorStoreManager

class StrategyRetriever:
    """
    Queries the strategy_knowledge ChromaDB collection.
    Used by the Strategy Agent to ground decisions in historical precedent.
    """
    def __init__(self):
        self.vector_store = VectorStoreManager(collection_name="strategy_knowledge")

    def get_stint_patterns(self, compound: str, stint_length: int, n_results: int = 5) -> str:
        """Retrieves historical strategy patterns for a given compound and current stint length."""
        query_text = (
            f"What strategy decisions were made for {compound} tyres "
            f"after approximately {stint_length} laps? Undercut or extend?"
        )
        results = self.vector_store.query(
            query_text=query_text,
            n_results=n_results,
            metadata_filter={"compound": compound.lower()}
        )
        if not results:
            return f"No historical strategy data found for {compound} at {stint_length} laps."
        docs = "\n".join([f"- {r['document']}" for r in results])
        return f"--- Historical Strategy Patterns ({compound.upper()} ~{stint_length} laps) ---\n{docs}"
