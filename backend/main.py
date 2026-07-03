import json
import os
import shutil
import uuid
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from fastapi import Cookie, Depends, FastAPI, File, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import auth
import db
from document_processor import process_file
from rag_engine import RAGEngine
from transcriber import MEDIA_EXTENSIONS, is_model_cached
from vector_store import VectorStore

STORAGE_DIR = Path(os.environ.get("STORAGE_DIR", "../storage")).resolve()
UPLOADS_DIR = STORAGE_DIR / "uploads"
CHROMA_DIR = STORAGE_DIR / "chroma"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

TEXT_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
ALLOWED_EXTENSIONS = TEXT_EXTENSIONS | MEDIA_EXTENSIONS

SESSION_COOKIE_NAME = "athenaeum_session"

app = FastAPI(title="Personal Knowledge LLM")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

db.init_db()

# Initialized once at startup -- embedding model + vector DB connection.
vector_store = VectorStore(persist_dir=str(CHROMA_DIR))
rag_engine = None  # created lazily so a missing GROQ_API_KEY doesn't crash startup


def get_rag_engine() -> RAGEngine:
    global rag_engine
    if rag_engine is None:
        rag_engine = RAGEngine(vector_store)
    return rag_engine


def get_current_user(athenaeum_session: str | None = Cookie(default=None)) -> dict:
    """
    FastAPI dependency: reads the session cookie, validates it, and returns
    the logged-in user's info. Every route that touches personal data
    (documents, conversations, queries) depends on this so it's automatically
    scoped to the right account.
    """
    user = auth.get_user_from_session(athenaeum_session)
    if not user:
        raise HTTPException(status_code=401, detail="Not logged in.")
    return user


def user_upload_dir(user_id: int) -> Path:
    d = UPLOADS_DIR / str(user_id)
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---------- Auth models ----------

class SignupRequest(BaseModel):
    email: str
    password: str


class LoginRequest(BaseModel):
    email: str
    password: str


# ---------- Auth routes ----------

@app.post("/api/auth/signup")
def signup(req: SignupRequest, response: Response):
    try:
        user_id = auth.create_user(req.email, req.password)
    except auth.AccountExistsError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    token = auth.create_session(user_id)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=auth.SESSION_LIFETIME_SECONDS,
        path="/",
    )
    return {"id": user_id, "email": req.email.strip().lower()}


@app.post("/api/auth/login")
def login(req: LoginRequest, response: Response):
    try:
        user_id = auth.authenticate_user(req.email, req.password)
    except auth.InvalidCredentialsError as e:
        raise HTTPException(status_code=401, detail=str(e))

    token = auth.create_session(user_id)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=auth.SESSION_LIFETIME_SECONDS,
        path="/",
    )
    return {"id": user_id, "email": req.email.strip().lower()}


@app.post("/api/auth/logout")
def logout(response: Response, athenaeum_session: str | None = Cookie(default=None)):
    if athenaeum_session:
        auth.delete_session(athenaeum_session)
    response.delete_cookie(SESSION_COOKIE_NAME, path="/")
    return {"status": "ok"}


@app.get("/api/auth/me")
def me(user: dict = Depends(get_current_user)):
    return user


# ---------- Query / documents models ----------

class QueryRequest(BaseModel):
    question: str
    top_k: int = 5
    source_filter: str | None = None
    history: list[dict] | None = None
    mode: str = "strict"


class TitleRequest(BaseModel):
    question: str
    answer: str


class ConversationCreateRequest(BaseModel):
    title: str | None = None


class ConversationTitleUpdate(BaseModel):
    title: str


class MessageCreateRequest(BaseModel):
    question: str
    answer: str
    sources: list[dict] = []


class JournalEntryRequest(BaseModel):
    entry_date: str  # "YYYY-MM-DD"
    entry_type: str = "book"  # "book" or "podcast"
    title: str
    mood: int  # 1-5
    notes: str = ""


# ---------- General ----------

@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/transcription-status")
def transcription_status():
    """
    Lets the frontend check, before or during an upload, whether the Whisper
    transcription model has already been downloaded -- so it can show an
    accurate "downloading model, this may take a while" message instead of
    the upload just looking stuck.
    """
    return {"model_cached": is_model_cached()}


# ---------- Documents (per-user) ----------

@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...), user: dict = Depends(get_current_user)):
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}.",
        )

    doc_id = uuid.uuid4().hex[:12]
    dest_path = user_upload_dir(user["id"]) / f"{doc_id}_{file.filename}"
    is_media = ext in MEDIA_EXTENSIONS

    try:
        with open(dest_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        chunks = process_file(str(dest_path), file.filename)
        num_added = vector_store.add_chunks(chunks, doc_id=doc_id, user_id=user["id"])

        return {
            "doc_id": doc_id,
            "filename": file.filename,
            "chunks_indexed": num_added,
            "transcribed": is_media,
            "status": "success",
        }
    except ValueError as e:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Processing failed: {e}")


@app.get("/api/documents")
def list_documents(user: dict = Depends(get_current_user)):
    return {"documents": vector_store.list_sources(user_id=user["id"])}


@app.delete("/api/documents/{source}")
def delete_document(source: str, user: dict = Depends(get_current_user)):
    deleted = vector_store.delete_source(source, user_id=user["id"])
    if deleted == 0:
        raise HTTPException(status_code=404, detail="Document not found in your knowledge base.")
    for f in user_upload_dir(user["id"]).glob(f"*_{source}"):
        f.unlink(missing_ok=True)
    return {"source": source, "chunks_deleted": deleted}


# ---------- Query ----------

@app.post("/api/query")
def query_knowledge_base(req: QueryRequest, user: dict = Depends(get_current_user)):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        engine = get_rag_engine()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    result = engine.answer(
        req.question,
        user_id=user["id"],
        top_k=req.top_k,
        source_filter=req.source_filter,
        history=req.history,
        mode=req.mode,
    )
    return result


@app.post("/api/generate-title")
def generate_title(req: TitleRequest, user: dict = Depends(get_current_user)):
    try:
        engine = get_rag_engine()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    title = engine.generate_title(req.question, req.answer)
    return {"title": title}


# ---------- Conversations (per-user, persisted in SQLite) ----------

@app.get("/api/conversations")
def list_conversations(user: dict = Depends(get_current_user)):
    with db.get_connection() as conn:
        rows = conn.execute(
            "SELECT id, title, created_at, updated_at FROM conversations "
            "WHERE user_id = ? ORDER BY updated_at DESC",
            (user["id"],),
        ).fetchall()
    return {
        "conversations": [
            {"id": r["id"], "title": r["title"], "updatedAt": r["updated_at"]}
            for r in rows
        ]
    }


@app.post("/api/conversations")
def create_conversation(req: ConversationCreateRequest, user: dict = Depends(get_current_user)):
    now = db.now()
    with db.get_connection() as conn:
        cursor = conn.execute(
            "INSERT INTO conversations (user_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (user["id"], req.title, now, now),
        )
        conv_id = cursor.lastrowid
    return {"id": conv_id, "title": req.title, "updatedAt": now}


@app.get("/api/conversations/{conv_id}")
def get_conversation(conv_id: int, user: dict = Depends(get_current_user)):
    with db.get_connection() as conn:
        conv = conn.execute(
            "SELECT id, title FROM conversations WHERE id = ? AND user_id = ?",
            (conv_id, user["id"]),
        ).fetchone()
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        messages = conn.execute(
            "SELECT question, answer, sources_json FROM messages "
            "WHERE conversation_id = ? ORDER BY id ASC",
            (conv_id,),
        ).fetchall()
    return {
        "id": conv["id"],
        "title": conv["title"],
        "messages": [
            {
                "question": m["question"],
                "answer": m["answer"],
                "sources": json.loads(m["sources_json"]),
            }
            for m in messages
        ],
    }


@app.post("/api/conversations/{conv_id}/messages")
def add_message(conv_id: int, req: MessageCreateRequest, user: dict = Depends(get_current_user)):
    with db.get_connection() as conn:
        conv = conn.execute(
            "SELECT id FROM conversations WHERE id = ? AND user_id = ?",
            (conv_id, user["id"]),
        ).fetchone()
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found.")

        now = db.now()
        conn.execute(
            "INSERT INTO messages (conversation_id, question, answer, sources_json, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (conv_id, req.question, req.answer, json.dumps(req.sources), now),
        )
        conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conv_id))
    return {"status": "ok"}


@app.patch("/api/conversations/{conv_id}")
def update_conversation_title(
    conv_id: int, req: ConversationTitleUpdate, user: dict = Depends(get_current_user)
):
    with db.get_connection() as conn:
        conv = conn.execute(
            "SELECT id FROM conversations WHERE id = ? AND user_id = ?",
            (conv_id, user["id"]),
        ).fetchone()
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        conn.execute("UPDATE conversations SET title = ? WHERE id = ?", (req.title, conv_id))
    return {"status": "ok"}


@app.delete("/api/conversations/{conv_id}")
def delete_conversation(conv_id: int, user: dict = Depends(get_current_user)):
    with db.get_connection() as conn:
        conv = conn.execute(
            "SELECT id FROM conversations WHERE id = ? AND user_id = ?",
            (conv_id, user["id"]),
        ).fetchone()
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
    return {"status": "ok"}


# ---------- Mood & Reading Journal (per-user) ----------

VALID_ENTRY_TYPES = {"book", "podcast"}


def _validate_journal_entry(req: JournalEntryRequest):
    if req.entry_type not in VALID_ENTRY_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"entry_type must be one of {sorted(VALID_ENTRY_TYPES)}.",
        )
    if not (1 <= req.mood <= 5):
        raise HTTPException(status_code=400, detail="mood must be between 1 and 5.")
    if not req.title.strip():
        raise HTTPException(status_code=400, detail="Title cannot be empty.")
    try:
        # Basic format check: YYYY-MM-DD
        year, month, day = req.entry_date.split("-")
        assert len(year) == 4 and len(month) == 2 and len(day) == 2
    except Exception:
        raise HTTPException(status_code=400, detail="entry_date must be in YYYY-MM-DD format.")


@app.post("/api/journal")
def create_journal_entry(req: JournalEntryRequest, user: dict = Depends(get_current_user)):
    _validate_journal_entry(req)
    with db.get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO journal_entries
                (user_id, entry_date, entry_type, title, mood, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (user["id"], req.entry_date, req.entry_type, req.title.strip(), req.mood, req.notes, db.now()),
        )
        entry_id = cursor.lastrowid
    return {
        "id": entry_id,
        "entry_date": req.entry_date,
        "entry_type": req.entry_type,
        "title": req.title.strip(),
        "mood": req.mood,
        "notes": req.notes,
    }


@app.get("/api/journal")
def list_journal_entries(
    user: dict = Depends(get_current_user),
    start: str | None = None,
    end: str | None = None,
):
    """List journal entries, optionally filtered to a date range (inclusive),
    most recent first. Dates are 'YYYY-MM-DD' strings."""
    query = "SELECT id, entry_date, entry_type, title, mood, notes FROM journal_entries WHERE user_id = ?"
    params: list = [user["id"]]
    if start:
        query += " AND entry_date >= ?"
        params.append(start)
    if end:
        query += " AND entry_date <= ?"
        params.append(end)
    query += " ORDER BY entry_date DESC, id DESC"

    with db.get_connection() as conn:
        rows = conn.execute(query, params).fetchall()

    return {
        "entries": [
            {
                "id": r["id"],
                "entry_date": r["entry_date"],
                "entry_type": r["entry_type"],
                "title": r["title"],
                "mood": r["mood"],
                "notes": r["notes"],
            }
            for r in rows
        ]
    }


@app.delete("/api/journal/{entry_id}")
def delete_journal_entry(entry_id: int, user: dict = Depends(get_current_user)):
    with db.get_connection() as conn:
        row = conn.execute(
            "SELECT id FROM journal_entries WHERE id = ? AND user_id = ?",
            (entry_id, user["id"]),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Journal entry not found.")
        conn.execute("DELETE FROM journal_entries WHERE id = ?", (entry_id,))
    return {"status": "ok"}


@app.get("/api/journal/heatmap")
def journal_heatmap(user: dict = Depends(get_current_user)):
    """
    Returns per-day entry counts and average mood for roughly the past year,
    formatted for a GitHub-style contribution heatmap.
    """
    with db.get_connection() as conn:
        rows = conn.execute(
            """
            SELECT entry_date, COUNT(*) AS count, AVG(mood) AS avg_mood
            FROM journal_entries
            WHERE user_id = ?
            GROUP BY entry_date
            """,
            (user["id"],),
        ).fetchall()

    return {
        "days": [
            {
                "date": r["entry_date"],
                "count": r["count"],
                "avgMood": round(r["avg_mood"], 2),
            }
            for r in rows
        ]
    }


@app.get("/api/journal/stats")
def journal_monthly_stats(user: dict = Depends(get_current_user)):
    """
    Returns monthly aggregates (entry count, average mood, breakdown by type)
    for trend charts, ordered chronologically.
    """
    with db.get_connection() as conn:
        rows = conn.execute(
            """
            SELECT
                substr(entry_date, 1, 7) AS month,
                COUNT(*) AS count,
                AVG(mood) AS avg_mood,
                SUM(CASE WHEN entry_type = 'book' THEN 1 ELSE 0 END) AS book_count,
                SUM(CASE WHEN entry_type = 'podcast' THEN 1 ELSE 0 END) AS podcast_count
            FROM journal_entries
            WHERE user_id = ?
            GROUP BY month
            ORDER BY month ASC
            """,
            (user["id"],),
        ).fetchall()

    return {
        "months": [
            {
                "month": r["month"],
                "count": r["count"],
                "avgMood": round(r["avg_mood"], 2),
                "bookCount": r["book_count"],
                "podcastCount": r["podcast_count"],
            }
            for r in rows
        ]
    }


# Serve the frontend
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
