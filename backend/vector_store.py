"""
Wraps ChromaDB (a local, on-disk vector database) plus a sentence-transformers
embedding model. This is the "Vector DB" + embedding layer of the RAG pipeline.
Everything here runs on CPU locally -- no cloud GPU or external embedding API
required.
"""

import uuid
from typing import List, Dict, Optional

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


class VectorStore:
    def __init__(self, persist_dir: str, collection_name: str = "knowledge_base"):
        self.client = chromadb.PersistentClient(
            path=persist_dir, settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )
        # Small, fast, good-quality general-purpose embedding model.
        # Runs entirely locally, ~80MB, no API key needed.
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")

    def add_chunks(self, chunks: List[Dict], doc_id: str, user_id: int) -> int:
        if not chunks:
            return 0

        texts = [c["text"] for c in chunks]
        embeddings = self.embedder.encode(texts, show_progress_bar=False).tolist()

        ids = [f"{doc_id}_{c['chunk_index']}_{uuid.uuid4().hex[:8]}" for c in chunks]
        metadatas = [
            {
                "source": c["source"],
                "chunk_index": c["chunk_index"],
                "doc_id": doc_id,
                "user_id": user_id,
            }
            for c in chunks
        ]

        self.collection.add(
            ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas
        )
        return len(chunks)

    def query(
        self,
        question: str,
        user_id: int,
        top_k: int = 5,
        source_filter: Optional[str] = None,
    ) -> List[Dict]:
        query_embedding = self.embedder.encode([question]).tolist()

        if source_filter:
            where = {"$and": [{"user_id": user_id}, {"source": source_filter}]}
        else:
            where = {"user_id": user_id}

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            where=where,
        )

        hits = []
        if results["documents"] and results["documents"][0]:
            for text, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                hits.append(
                    {
                        "text": text,
                        "source": meta.get("source", "unknown"),
                        "chunk_index": meta.get("chunk_index"),
                        "relevance": round(1 - dist, 4),  # cosine distance -> similarity
                    }
                )
        return hits

    def list_sources(self, user_id: int) -> List[Dict]:
        """Return distinct documents currently in this user's knowledge base."""
        all_items = self.collection.get(where={"user_id": user_id})
        seen = {}
        for meta in all_items.get("metadatas", []):
            src = meta.get("source", "unknown")
            doc_id = meta.get("doc_id", "unknown")
            if src not in seen:
                seen[src] = {"source": src, "doc_id": doc_id, "chunks": 0}
            seen[src]["chunks"] += 1
        return list(seen.values())

    def delete_source(self, source: str, user_id: int) -> int:
        matching = self.collection.get(
            where={"$and": [{"user_id": user_id}, {"source": source}]}
        )
        ids = matching.get("ids", [])
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def count(self) -> int:
        return self.collection.count()
