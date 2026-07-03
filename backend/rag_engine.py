"""
Retrieval-Augmented Generation engine. Retrieves relevant chunks from the
vector store, then asks Groq's LLM to answer the user's question using only
that retrieved context (with source citations back to the original file).
Also supports conversational follow-ups by including recent chat history.
"""

import os
from typing import List, Dict, Optional

from groq import Groq

from vector_store import VectorStore

SYSTEM_PROMPT_STRICT = """You are a personal knowledge assistant. You answer questions \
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
- The conversation may include earlier questions and answers. Use them only to \
understand what the user is referring to (e.g. pronouns like "it" or "that"), \
never as a source of facts -- facts must always come from the context excerpts \
in the current turn.
"""

SYSTEM_PROMPT_EXPANDED = """You are a personal knowledge and study assistant. Use \
the context excerpts below, from the user's own uploaded documents and notes, as \
the anchor and starting point for your answer.

Rules:
- Start from what the context excerpts say, and cite them the way you normally \
would (e.g. "According to invoice_march.pdf...").
- You MAY supplement the context with well-established general knowledge on the \
same topic to make the answer complete and thorough -- for example, filling in \
related concepts, standard terminology, or structure that a textbook or exam \
answer would include, even if it is not explicitly in the uploaded material.
- Clearly distinguish the two: keep source citations for anything grounded in \
the user's documents, and label supplementary material with a short marker like \
"(general knowledge)" so the user always knows what came from their own material \
versus general knowledge.
- Only add general knowledge that is well-established and uncontroversial -- \
never invent specific statistics, quotes, or details that could be wrong.
- Structure longer answers clearly (headings, numbered points) when that suits \
the question, such as exam-style or "explain in detail" requests.
- The conversation may include earlier questions and answers. Use them only to \
understand what the user is referring to (e.g. pronouns like "it" or "that"), \
never as a source of facts on their own.
"""

MAX_HISTORY_TURNS = 6  # how many prior Q&A pairs to include, keeps prompts bounded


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

    def answer(
        self,
        question: str,
        user_id: int,
        top_k: int = 5,
        source_filter: str = None,
        history: Optional[List[Dict]] = None,
        mode: str = "strict",
    ) -> Dict:
        hits = self.store.query(question, user_id=user_id, top_k=top_k, source_filter=source_filter)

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

        expanded = mode == "expanded"

        instruction = (
            "Answer the question thoroughly, using the context above as your "
            "anchor and supplementing with general knowledge where it helps, "
            "per your instructions."
            if expanded
            else "Answer the question using only the context above."
        )

        user_prompt = f"""Context excerpts from the knowledge base:

{context_block}

---

Question: {question}

{instruction}"""

        system_prompt = SYSTEM_PROMPT_EXPANDED if expanded else SYSTEM_PROMPT_STRICT
        messages = [{"role": "system", "content": system_prompt}]

        # Fold in recent turns so the model can resolve follow-ups like
        # "what about X" -- capped to keep the prompt from growing unbounded.
        for turn in (history or [])[-MAX_HISTORY_TURNS:]:
            q = (turn.get("question") or "").strip()
            a = (turn.get("answer") or "").strip()
            if q and a:
                messages.append({"role": "user", "content": q})
                messages.append({"role": "assistant", "content": a})

        messages.append({"role": "user", "content": user_prompt})

        completion = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2,
            max_tokens=1800 if expanded else 1000,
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

        return {"answer": answer_text, "sources": sources, "mode": mode}

    def generate_title(self, question: str, answer: str) -> str:
        """
        Produce a short, ChatGPT-style conversation title (3-6 words) from the
        first Q&A exchange of a new conversation. Falls back to a trimmed
        version of the question itself if the model call fails for any reason.
        """
        fallback = (question.strip()[:48] + "…") if len(question.strip()) > 48 else question.strip()

        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Generate a short title (3-6 words) summarizing this "
                            "conversation. No quotes, no punctuation at the end, "
                            "no prefix like 'Title:'. Just the title itself."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Question: {question}\n\nAnswer: {answer[:300]}",
                    },
                ],
                temperature=0.3,
                max_tokens=20,
            )
            title = completion.choices[0].message.content.strip().strip('"').strip("'")
            return title if title else fallback
        except Exception:
            return fallback
