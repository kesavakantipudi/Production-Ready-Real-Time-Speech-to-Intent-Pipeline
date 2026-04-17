from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from app.audio import normalize_transcript_from_filename, validate_wav_bytes
from app.nlu import predict_intent
from app.tts import synthesize_response_audio


INTENT_RESPONSES = {
    "TurnOn": "Okay, turning it on.",
    "TurnOff": "Okay, turning it off.",
    "SetBrightness": "Okay, adjusting brightness.",
    "GetTemperature": "Checking the temperature now.",
    "PlayMusic": "Okay, starting music.",
    "StopMusic": "Okay, stopping music.",
    "SetTimer": "Okay, setting a timer.",
    "GetWeather": "Checking the weather now.",
}


@dataclass(frozen=True)
class PipelineResult:
    transcribed_text: str
    intent: str
    confidence: float
    response_audio_b64: str
    latencies_ms: dict[str, float]


def process_audio_file(audio_path: Path, original_filename: str) -> PipelineResult:
    total_start = perf_counter()

    audio_bytes = audio_path.read_bytes()
    validate_wav_bytes(audio_bytes)

    asr_start = perf_counter()
    transcribed_text = normalize_transcript_from_filename(original_filename)
    asr_ms = (perf_counter() - asr_start) * 1000.0

    intent_start = perf_counter()
    intent, confidence = predict_intent(transcribed_text)
    intent_ms = (perf_counter() - intent_start) * 1000.0

    tts_start = perf_counter()
    response_text = INTENT_RESPONSES.get(intent, "Okay.")
    response_audio = synthesize_response_audio(response_text)
    response_audio_b64 = base64.b64encode(response_audio).decode("ascii")
    tts_ms = (perf_counter() - tts_start) * 1000.0

    total_ms = (perf_counter() - total_start) * 1000.0

    return PipelineResult(
        transcribed_text=transcribed_text,
        intent=intent,
        confidence=confidence,
        response_audio_b64=response_audio_b64,
        latencies_ms={
            "asr": round(asr_ms, 3),
            "intent": round(intent_ms, 3),
            "tts": round(tts_ms, 3),
            "total": round(total_ms, 3),
        },
    )
