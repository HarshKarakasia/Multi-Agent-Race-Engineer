import chromadb
from typing import List, Dict, Any
from src.core.config import settings

class VectorStoreManager:
    """
    Real ChromaDB connection manager.
    Each agent uses a named collection for domain isolation.
    """
    def __init__(self, collection_name: str):
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=settings.chroma_db_path)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        self._cache = {}
        print(f"[VectorStore] Connected to '{collection_name}' ({self.collection.count()} docs)")

    def add_documents(self, documents: List[str], metadatas: List[Dict[str, Any]], ids: List[str]):
        """Upserts documents into the collection."""
        self.collection.upsert(documents=documents, metadatas=metadatas, ids=ids)
        print(f"[VectorStore] Upserted {len(documents)} docs into '{self.collection_name}'.")

    def query(self, query_text: str, n_results: int = 3, metadata_filter: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        Queries the collection with semantic search.
        Returns list of dicts with 'document' and 'metadata' keys.
        Results are cached in-memory to prevent duplicate ChromaDB queries.
        """
        # Simple cache key based on query parameters
        cache_key = f"{query_text}_{n_results}_{metadata_filter}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        kwargs = {"query_texts": [query_text], "n_results": min(n_results, self.collection.count())}
        if metadata_filter:
            kwargs["where"] = metadata_filter

        results = self.collection.query(**kwargs)

        output = []
        for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
            output.append({"document": doc, "metadata": meta})
            
        self._cache[cache_key] = output
        return output
