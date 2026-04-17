from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.audio import validate_wav_bytes
from app.pipeline import process_audio_file


app = FastAPI(title="Speech-to-Intent Pipeline", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/process-intent")
async def process_intent(audio: UploadFile | None = File(default=None)) -> dict:
    if audio is None:
        raise HTTPException(status_code=400, detail="audio file is required")

    filename = audio.filename or "audio.wav"
    if not filename.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="audio must be a .wav file")

    raw_bytes = await audio.read()
    try:
        validate_wav_bytes(raw_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_file:
        temp_file.write(raw_bytes)
        temp_path = Path(temp_file.name)

    try:
        result = process_audio_file(temp_path, filename)
    finally:
        temp_path.unlink(missing_ok=True)

    return {
        "transcribed_text": result.transcribed_text,
        "intent": result.intent,
        "confidence": result.confidence,
        "response_audio_b64": result.response_audio_b64,
        "latencies_ms": result.latencies_ms,
    }
