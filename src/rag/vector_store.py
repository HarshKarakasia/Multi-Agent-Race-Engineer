import json
import chromadb
from typing import List, Dict, Any, Optional
from src.core.config import settings


class VectorStoreManager:
    """
    ChromaDB connection manager with semantic query and exact metadata lookup.
    Each agent uses a named collection for domain isolation.
    """
    def __init__(self, collection_name: str):
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=settings.chroma_db_path)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        self._cache: Dict[str, List[Dict[str, Any]]] = {}
        print(f"[VectorStore] Connected to '{collection_name}' ({self.collection.count()} docs)")

    def add_documents(self, documents: List[str], metadatas: List[Dict[str, Any]], ids: List[str]):
        """Upserts documents into the collection and clears the in-memory cache."""
        self.collection.upsert(documents=documents, metadatas=metadatas, ids=ids)
        self._cache.clear()
        print(f"[VectorStore] Upserted {len(documents)} docs into '{self.collection_name}'.")

    def get_by_filter(self, metadata_filter: Dict[str, Any], limit: int = 5) -> List[Dict[str, Any]]:
        """Deterministic metadata lookup without vector similarity scoring."""
        if self.collection.count() == 0:
            return []

        cache_key = f"get_{limit}_{json.dumps(metadata_filter, sort_keys=True)}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        results = self.collection.get(where=metadata_filter, limit=limit)
        output = [
            {"document": doc, "metadata": meta}
            for doc, meta in zip(results.get("documents", []), results.get("metadatas", []))
        ]
        self._cache[cache_key] = output
        return output

    def query(
        self,
        query_text: str,
        n_results: int = 3,
        metadata_filter: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Queries the collection with semantic search.
        Returns list of dicts with 'document' and 'metadata' keys.
        """
        total_docs = self.collection.count()
        if total_docs == 0 or n_results <= 0:
            return []

        cache_key = f"q_{query_text}_{n_results}_{json.dumps(metadata_filter, sort_keys=True)}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        kwargs: Dict[str, Any] = {
            "query_texts": [query_text],
            "n_results": min(n_results, total_docs),
        }
        if metadata_filter:
            kwargs["where"] = metadata_filter

        results = self.collection.query(**kwargs)
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        output = [{"document": doc, "metadata": meta} for doc, meta in zip(docs, metas)]
        self._cache[cache_key] = output
        return output
