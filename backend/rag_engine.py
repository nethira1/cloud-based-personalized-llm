"""
Retrieval-Augmented Generation engine. Retrieves relevant chunks from the
vector store, then asks Groq's LLM to answer the user's question using only
that retrieved context (with source citations back to the original file).
"""

import os
from typing import List, Dict

from groq import Groq

from vector_store import VectorStore

SYSTEM_PROMPT = """You are a personal knowledge assistant. You answer questions \
using ONLY the context excerpts provided below, which come from the user's own \
uploaded documents and notes.

Rules:
- Base your answer strictly on the provided context. Do not use outside knowledge.
- If the context does not contain enough information to answer, say so clearly \
instead of guessing.
- When you use information from a specific excerpt, mention which source it came \
from (e.g. "According to invoice_march.pdf...").
- Be concise and direct. Use plain language.
- If multiple sources disagree, point that out rather than picking one silently.
"""


class RAGEngine:
    def __init__(self, vector_store: VectorStore):
        self.store = vector_store
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Add it to backend/.env (see .env.example)."
            )
        self.client = Groq(api_key=api_key)
        self.model = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")

    def answer(self, question: str, top_k: int = 5, source_filter: str = None) -> Dict:
        hits = self.store.query(question, top_k=top_k, source_filter=source_filter)

        if not hits:
            return {
                "answer": (
                    "I don't have any documents to search yet. Upload some PDFs, "
                    "notes, or transcripts first, then ask again."
                ),
                "sources": [],
            }

        context_block = "\n\n---\n\n".join(
            f"[Source: {h['source']}, chunk {h['chunk_index']}]\n{h['text']}"
            for h in hits
        )

        user_prompt = f"""Context excerpts from the knowledge base:

{context_block}

---

Question: {question}

Answer the question using only the context above."""

        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=1000,
        )

        answer_text = completion.choices[0].message.content

        sources = [
            {
                "source": h["source"],
                "relevance": h["relevance"],
                "preview": h["text"][:180] + ("..." if len(h["text"]) > 180 else ""),
            }
            for h in hits
        ]

        return {"answer": answer_text, "sources": sources}
