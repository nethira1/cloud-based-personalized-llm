# Athenaeum — Personal Knowledge LLM

A self-hosted RAG (Retrieval-Augmented Generation) app: upload your own PDFs,
notes, and transcripts, and ask questions that get answered using only your
material — with sources cited back to the original document.

## How it works (the RAG pipeline)

```
Upload → [audio/video: transcribe with faster-whisper] → Extract text
       → Chunk (800 words, 150 overlap)
       → Embed locally (sentence-transformers) → Store in ChromaDB
Ask    → Embed question → Retrieve top-k similar chunks
       → Send chunks + question to Groq LLM → Answer with citations
```

| Layer              | Technology                          | Notes                              |
|--------------------|--------------------------------------|-------------------------------------|
| Vector DB          | ChromaDB (persistent, local)         | Stand-in for Pinecone/Weaviate      |
| Embeddings         | `sentence-transformers` (MiniLM-L6)  | Runs on CPU, no API key needed      |
| Transcription      | `faster-whisper` ("base" model)      | Runs on CPU, no API key needed      |
| LLM (Q&A)          | Groq API (Llama 3.3 70B by default)  | Fast inference, needs a free key    |
| Storage            | Local filesystem                     | Stand-in for S3/cloud storage       |
| Backend            | FastAPI                              |                                      |
| Frontend           | Plain HTML/CSS/JS                    | No build step needed                |

## Setup

### 1. Install ffmpeg (required for audio/video transcription)

Audio/video files are converted to WAV via ffmpeg before transcription.

```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg

# Windows
winget install ffmpeg
```

Skip this step if you only plan to upload PDF/DOCX/TXT/MD — everything
else still works without ffmpeg.

### 2. Install backend dependencies

```bash
cd backend
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

> First install will download the embedding model (~80MB), the Whisper
> "base" model (~150MB, downloaded on first transcription, not install),
> and torch — expect this step to take a few minutes and ~2-3GB of disk.

### 3. Get a Groq API key

Sign up free at [console.groq.com/keys](https://console.groq.com/keys) and
copy the key.

### 4. Configure environment

```bash
cp .env.example .env
```

Edit `.env` and paste your key:

```
GROQ_API_KEY=gsk_your_actual_key_here
```

### 5. Run the app

```bash
cd backend
uvicorn main:app --reload --port 8000
```

Open **http://localhost:8000** in your browser. The frontend is served
directly by the backend — no separate step needed.

## Using it

1. Drag a PDF, DOCX, TXT, or MD file onto the upload zone (left panel).
2. Wait for "chunks indexed" confirmation.
3. Ask a question in the box at the bottom — answers cite which document
   and chunk they came from.
4. Remove a document any time with the ✕ on its card; its chunks are
   deleted from the vector store immediately.

### Video/audio notes

Audio (`.mp3`, `.wav`, `.m4a`, `.flac`, `.ogg`, `.aac`) and video
(`.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`) files are transcribed
automatically on upload using `faster-whisper`, running locally with no
API key needed. Longer files take longer to process — the UI shows a
"Transcribing…" status while this happens. Transcripts are timestamped
per segment and then chunked and indexed like any other document.

Requires ffmpeg to be installed on the machine running the backend (see
Setup step 1). The first transcription downloads the Whisper "base"
model (~150MB) automatically.

## Project structure

```
knowledge-llm/
├── backend/
│   ├── main.py               # FastAPI app + routes
│   ├── document_processor.py # Text extraction + chunking
│   ├── transcriber.py        # Audio/video transcription (faster-whisper)
│   ├── vector_store.py       # ChromaDB + embeddings wrapper
│   ├── rag_engine.py         # Retrieval + Groq answer generation
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   └── index.html            # Single-file UI
└── storage/
    ├── uploads/               # Original uploaded files
    └── chroma/                # Persistent vector DB
```

## Scaling to real cloud (optional next step)

This runs entirely on one machine today. To move pieces to the cloud later:

- **Vector DB** → swap `chromadb.PersistentClient` for a hosted Pinecone/
  Weaviate/Qdrant client in `vector_store.py` (same interface, few line change).
- **Storage** → swap local file writes in `main.py` for S3 `put_object` calls.
- **GPU inference** → if you want to self-host the LLM instead of using Groq's
  hosted API, swap `rag_engine.py`'s Groq client for a vLLM/Ollama endpoint
  running on a GPU instance.

## Troubleshooting

- **"GROQ_API_KEY is not set"** — check `.env` exists in `backend/` and has
  a real key (not the placeholder).
- **Upload fails with "Unsupported file type"** — only `.pdf`, `.docx`,
  `.txt`, `.md` are supported. Convert other formats first.
- **First upload is slow** — the embedding model loads into memory on first
  use; subsequent uploads are fast. The same applies to the first audio/video
  upload, which also downloads and loads the Whisper model.
- **"Could not process this audio/video file"** — usually means ffmpeg isn't
  installed or isn't on your PATH. Run `ffmpeg -version` to check.
