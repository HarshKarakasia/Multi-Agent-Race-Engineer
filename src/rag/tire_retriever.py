from src.rag.vector_store import VectorStoreManager

class TireRetriever:
    """
    Queries the tire_knowledge ChromaDB collection.
    Filters by compound to prevent cross-compound hallucination.
    """
    def __init__(self):
        self.vector_store = VectorStoreManager(collection_name="tire_knowledge")

    def get_compound_data(self, compound: str, n_results: int = 5) -> str:
        """Retrieves historical stint patterns for a specific compound."""
        query_text = f"How long does a {compound} tyre last and when does it typically degrade?"
        results = self.vector_store.query(
            query_text=query_text,
            n_results=n_results,
            metadata_filter={"compound": compound.lower()}
        )
        if not results:
            return f"No historical data found for compound: {compound}"
        docs = "\n".join([f"- {r['document']}" for r in results])
        return f"--- Historical {compound.upper()} Tyre Data ---\n{docs}"
