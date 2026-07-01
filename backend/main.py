import os
import shutil
import uuid
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from document_processor import process_file
from vector_store import VectorStore
from rag_engine import RAGEngine
from transcriber import MEDIA_EXTENSIONS, is_model_cached

STORAGE_DIR = Path(os.environ.get("STORAGE_DIR", "../storage")).resolve()
UPLOADS_DIR = STORAGE_DIR / "uploads"
CHROMA_DIR = STORAGE_DIR / "chroma"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

TEXT_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
ALLOWED_EXTENSIONS = TEXT_EXTENSIONS | MEDIA_EXTENSIONS

app = FastAPI(title="Personal Knowledge LLM")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialized once at startup -- embedding model + vector DB connection.
vector_store = VectorStore(persist_dir=str(CHROMA_DIR))
rag_engine = None  # created lazily so a missing GROQ_API_KEY doesn't crash startup


def get_rag_engine() -> RAGEngine:
    global rag_engine
    if rag_engine is None:
        rag_engine = RAGEngine(vector_store)
    return rag_engine


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5
    source_filter: str | None = None


@app.get("/api/health")
def health():
    return {"status": "ok", "documents_indexed": vector_store.count()}


@app.get("/api/transcription-status")
def transcription_status():
    """
    Lets the frontend check, before or during an upload, whether the Whisper
    transcription model has already been downloaded -- so it can show an
    accurate "downloading model, this may take a while" message instead of
    the upload just looking stuck.
    """
    return {"model_cached": is_model_cached()}


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}.",
        )

    doc_id = uuid.uuid4().hex[:12]
    dest_path = UPLOADS_DIR / f"{doc_id}_{file.filename}"
    is_media = ext in MEDIA_EXTENSIONS

    try:
        with open(dest_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        chunks = process_file(str(dest_path), file.filename)
        num_added = vector_store.add_chunks(chunks, doc_id=doc_id)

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
        # ffmpeg / transcription failures surface here with a clear message
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Processing failed: {e}")


@app.post("/api/query")
def query_knowledge_base(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        engine = get_rag_engine()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    result = engine.answer(
        req.question, top_k=req.top_k, source_filter=req.source_filter
    )
    return result


@app.get("/api/documents")
def list_documents():
    return {"documents": vector_store.list_sources()}


@app.delete("/api/documents/{source}")
def delete_document(source: str):
    deleted = vector_store.delete_source(source)
    if deleted == 0:
        raise HTTPException(status_code=404, detail="Document not found in knowledge base.")
    # also remove the underlying file(s) on disk
    for f in UPLOADS_DIR.glob(f"*_{source}"):
        f.unlink(missing_ok=True)
    return {"source": source, "chunks_deleted": deleted}


# Serve the frontend
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
