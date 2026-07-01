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

    def add_chunks(self, chunks: List[Dict], doc_id: str) -> int:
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
            }
            for c in chunks
        ]

        self.collection.add(
            ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas
        )
        return len(chunks)

    def query(self, question: str, top_k: int = 5, source_filter: Optional[str] = None) -> List[Dict]:
        query_embedding = self.embedder.encode([question]).tolist()

        where = {"source": source_filter} if source_filter else None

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

    def list_sources(self) -> List[Dict]:
        """Return distinct documents currently in the knowledge base."""
        all_items = self.collection.get()
        seen = {}
        for meta in all_items.get("metadatas", []):
            src = meta.get("source", "unknown")
            doc_id = meta.get("doc_id", "unknown")
            if src not in seen:
                seen[src] = {"source": src, "doc_id": doc_id, "chunks": 0}
            seen[src]["chunks"] += 1
        return list(seen.values())

    def delete_source(self, source: str) -> int:
        matching = self.collection.get(where={"source": source})
        ids = matching.get("ids", [])
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def count(self) -> int:
        return self.collection.count()
