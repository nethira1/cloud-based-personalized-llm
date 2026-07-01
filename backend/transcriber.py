"""
Transcribes audio and video files to text using faster-whisper (runs locally
on CPU, no API key needed). The resulting transcript is then fed through the
same chunking pipeline as any other document.
"""

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
MEDIA_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS

WHISPER_MODEL_SIZE = "base"
WHISPER_REPO_ID = "Systran/faster-whisper-base"  # what faster-whisper downloads under the hood

_model = None  # loaded lazily, once, on first transcription


def is_model_cached() -> bool:
    """
    Check whether the Whisper model has already been downloaded to the local
    Hugging Face cache. Used so the frontend can warn the user before a slow
    first-time download instead of the upload just looking stuck.
    """
    cache_home = os.environ.get("HF_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache", "huggingface"
    )
    model_dir_name = "models--" + WHISPER_REPO_ID.replace("/", "--")
    model_path = Path(cache_home) / "hub" / model_dir_name

    if not model_path.exists():
        return False

    # A fully-downloaded model has a snapshot folder containing model.bin (or
    # model.safetensors) rather than just a stub/lock file from an interrupted
    # download.
    for snapshot in (model_path / "snapshots").glob("*"):
        if any(f.name.startswith("model.") for f in snapshot.glob("model.*")):
            return True
    return False


def _get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        # "base" balances speed and accuracy well for CPU-only personal use.
        # Swap to "small" or "medium" for better accuracy at the cost of speed,
        # or "large-v3" if you have a GPU available.
        _model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
    return _model


def _ensure_wav(input_path: str) -> str:
    """
    Extract/convert audio to a 16kHz mono WAV file using ffmpeg, which
    faster-whisper reads reliably regardless of the original container
    (mp4, mov, mp3, etc). Returns the path to the temp WAV file.
    """
    tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_wav.close()

    result = subprocess.run(
        [
            "ffmpeg", "-y", "-i", input_path,
            "-ar", "16000", "-ac", "1", "-vn",
            tmp_wav.name,
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        Path(tmp_wav.name).unlink(missing_ok=True)
        raise RuntimeError(
            "Could not process this audio/video file. Make sure ffmpeg is "
            f"installed and the file isn't corrupted. Details: {result.stderr[-300:]}"
        )

    return tmp_wav.name


def transcribe(file_path: str, filename: str, progress_cb: Optional[callable] = None) -> str:
    """
    Transcribe an audio or video file to plain text. progress_cb, if given,
    is called with a short status string as transcription proceeds.
    """
    wav_path = _ensure_wav(file_path)
    try:
        model = _get_model()
        if progress_cb:
            progress_cb("Transcribing audio…")

        segments, info = model.transcribe(wav_path, beam_size=5)

        lines = []
        for seg in segments:
            timestamp = f"[{_format_ts(seg.start)}]"
            lines.append(f"{timestamp} {seg.text.strip()}")

        transcript = "\n".join(lines)
        if not transcript.strip():
            raise ValueError("No speech detected in this file.")

        return transcript
    finally:
        Path(wav_path).unlink(missing_ok=True)


def _format_ts(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"
