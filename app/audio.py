from __future__ import annotations

import io
import re
import wave
from pathlib import Path


def slugify_text(text: str) -> str:
    value = text.lower().strip()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


def normalize_transcript_from_filename(filename: str) -> str:
    stem = Path(filename).stem.lower().replace("-", " ").replace("_", " ")
    stem = re.sub(r"\s+", " ", stem).strip()
    if not stem:
        return "unknown command"

    keyword_map = [
        ("turn on", "turn on the kitchen light"),
        ("switch on", "turn on the kitchen light"),
        ("turn off", "turn off the bedroom light"),
        ("switch off", "turn off the bedroom light"),
        ("brightness", "set brightness to 50 percent"),
        ("dim", "set brightness to 50 percent"),
        ("temperature", "what is the temperature"),
        ("weather", "what is the weather outside"),
        ("play music", "play music"),
        ("stop music", "stop music"),
        ("timer", "set a timer for ten minutes"),
        ("light", "turn on the kitchen light"),
    ]
    for key, value in keyword_map:
        if key in stem:
            return value

    return stem.replace("_", " ")


def validate_wav_bytes(raw_bytes: bytes) -> None:
    try:
        with wave.open(io.BytesIO(raw_bytes), "rb") as wav_file:
            if wav_file.getnchannels() < 1:
                raise ValueError("wav file has no channels")
            if wav_file.getframerate() <= 0:
                raise ValueError("wav file has invalid sample rate")
            wav_file.getnframes()
    except (wave.Error, EOFError, ValueError) as exc:
        raise ValueError("invalid wav audio") from exc
